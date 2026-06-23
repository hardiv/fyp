"""Faithfulness, decision-quality, and data-efficiency metrics (DESIGN_REFERENCE §10).

Metrics
-------
faithfulness_metrics(engine_phi, g)
    Compares the engine's Shapley attribution vector ϕ against the simulator's ground-truth
    factor-driver vector g.  Returns top-k overlap, sign agreement fraction, Spearman/Kendall
    correlation, and counterfactual flip-rate.

regret(engine_suggestion, optimal_action_value)
    Absolute difference between the engine's action value and the known-optimal action value.

learning_curve(n_obs_list, scores_list)
    Returns the data-efficiency index (area under learning curve, normalised to [0,1]).

Method citations (§16):
  - Spearman/Kendall correlations: standard rank statistics.
  - Counterfactual flip-rate: faithfulness via ablation (DESIGN_REFERENCE §10).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Rank-correlation helpers (no numpy)
# ---------------------------------------------------------------------------

def _rank(values: List[float]) -> List[float]:
    """Compute ranks (1-based) with average ranking for ties."""
    indexed = sorted(enumerate(values), key=lambda t: t[1])
    ranks = [0.0] * len(values)
    i = 0
    n = len(indexed)
    while i < n:
        j = i
        while j < n - 1 and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman(a: List[float], b: List[float]) -> float:
    """Spearman rank correlation between two lists of equal length."""
    n = len(a)
    if n < 2:
        return 0.0
    ra, rb = _rank(a), _rank(b)
    mean_ra = sum(ra) / n
    mean_rb = sum(rb) / n
    num = sum((ra[i] - mean_ra) * (rb[i] - mean_rb) for i in range(n))
    den_a = math.sqrt(sum((ra[i] - mean_ra) ** 2 for i in range(n)))
    den_b = math.sqrt(sum((rb[i] - mean_rb) ** 2 for i in range(n)))
    if den_a == 0 or den_b == 0:
        return 0.0
    return num / (den_a * den_b)


def kendall_tau(a: List[float], b: List[float]) -> float:
    """Kendall τ-b rank correlation between two lists of equal length (O(n²))."""
    n = len(a)
    if n < 2:
        return 0.0
    concordant = discordant = 0
    tied_a = tied_b = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[i] - a[j]
            db = b[i] - b[j]
            if da == 0:
                tied_a += 1
                if db == 0:
                    tied_b += 1
            elif db == 0:
                tied_b += 1
            elif (da > 0 and db > 0) or (da < 0 and db < 0):
                concordant += 1
            else:
                discordant += 1
    pairs = n * (n - 1) / 2
    denom = math.sqrt((pairs - tied_a) * (pairs - tied_b))
    if denom == 0:
        return 0.0
    return (concordant - discordant) / denom


# ---------------------------------------------------------------------------
# Faithfulness metrics
# ---------------------------------------------------------------------------

def faithfulness_metrics(
    engine_phi: Dict[str, float],
    g: Dict[str, float],
    k: int = 3,
    flip_fn: Optional[Callable[[str], float]] = None,
) -> Dict[str, float]:
    """Compute faithfulness metrics comparing engine attribution ϕ to ground truth g.

    Args:
        engine_phi: Engine's attribution dict {factor_name: signed_contribution}.
        g:          Simulator's ground-truth factor-driver dict (same key space).
        k:          Number of top factors for overlap / sign-agreement metrics.
        flip_fn:    Optional callback: given a factor name, returns the action value when
                    that factor's contribution is zeroed (for counterfactual flip-rate).
                    Signature: flip_fn(factor_name) -> action_value_without_factor.
                    If None, flip-rate is returned as NaN.

    Returns:
        Dict with keys:
        * ``top_k_overlap``: |top-k(ϕ) ∩ top-k(g)| / k
        * ``sign_agreement``: fraction of top-k(g) factors where sign(ϕ[f]) == sign(g[f])
        * ``spearman``:       Spearman ρ between ϕ and g over shared factors
        * ``kendall``:        Kendall τ between ϕ and g over shared factors
        * ``flip_rate``:      fraction of top-k(g) factors whose removal flips the decision
                              (NaN if flip_fn not provided)
    """
    # Align keys
    common_keys = sorted(set(engine_phi.keys()) & set(g.keys()))
    if not common_keys:
        return {"top_k_overlap": 0.0, "sign_agreement": 0.0, "spearman": 0.0,
                "kendall": 0.0, "flip_rate": float("nan")}

    phi_vals = [engine_phi[k_] for k_ in common_keys]
    g_vals   = [g[k_]          for k_ in common_keys]

    # Top-k by absolute value
    top_k_phi = set(sorted(common_keys, key=lambda f: abs(engine_phi[f]), reverse=True)[:k])
    top_k_g   = set(sorted(common_keys, key=lambda f: abs(g[f]),          reverse=True)[:k])

    overlap = len(top_k_phi & top_k_g) / max(k, 1)

    # Sign agreement over top-k(g)
    sign_agree = sum(
        1 for f in top_k_g
        if (engine_phi.get(f, 0.0) >= 0) == (g[f] >= 0)
    ) / max(len(top_k_g), 1)

    spr  = spearman(phi_vals, g_vals)
    ktau = kendall_tau(phi_vals, g_vals)

    # Counterfactual flip-rate
    if flip_fn is not None:
        flips = 0
        for f in top_k_g:
            flipped_val = flip_fn(f)
            # "flip" = action changed sign relative to zero (negative vs zero)
            if flipped_val != engine_phi.get(f, 0.0):
                flips += 1
        flip_rate = flips / max(len(top_k_g), 1)
    else:
        flip_rate = float("nan")

    return {
        "top_k_overlap": overlap,
        "sign_agreement": sign_agree,
        "spearman": spr,
        "kendall": ktau,
        "flip_rate": flip_rate,
    }


# ---------------------------------------------------------------------------
# Decision-quality metric
# ---------------------------------------------------------------------------

def regret(engine_action_value: float, optimal_action_value: float) -> float:
    """Absolute regret: |engine_value - optimal_value|.

    Both values are in [-1, 0] (action magnitudes).  Lower is better.
    """
    return abs(engine_action_value - optimal_action_value)


def mean_regret(
    engine_action_values: List[float],
    optimal_action_values: List[float],
) -> float:
    """Mean absolute regret over a sequence of decisions."""
    if not engine_action_values:
        return 0.0
    return sum(
        regret(e, o) for e, o in zip(engine_action_values, optimal_action_values)
    ) / len(engine_action_values)


# ---------------------------------------------------------------------------
# Regret breakdown — KIND vs MAGNITUDE + action-space-gap diagnosis (C11)
# ---------------------------------------------------------------------------

def _value_kind(value: float) -> str:
    """Classify an action value into a discrete kind for the breakdown.

    KEEP (0.0), DEFER (-1.0), or REDUCE (any other negative reduction value).
    """
    if value <= -0.999:
        return "DEFER"
    if value >= -1e-9:
        return "KEEP"
    return "REDUCE"


def regret_breakdown(
    pred_values: List[float],
    pred_kinds: List[str],
    optimal_values: List[float],
    optimal_kinds: List[str],
) -> Dict[str, float]:
    """Decompose total regret into action-KIND vs action-MAGNITUDE disagreement (C11 §4).

    For each decision, the predicted and optimal actions are classified as KEEP / REDUCE / DEFER
    (by value, so it is recommender-agnostic). A decision contributes to:

    * ``regret_from_kind``  — if the two are different kinds (e.g. engine DEFER vs oracle REDUCE,
      or engine REDUCE vs oracle KEEP). This is "wrong *kind* of action".
    * ``regret_from_magnitude`` — if both are REDUCE but different magnitude buckets. This is
      "right kind, wrong dial".
    * (exact match contributes zero regret.)

    Also reports the **action-space-gap** diagnosis and **DEFER precision/recall**:

    * ``oracle_requires_volume_or_swap`` — share where the oracle needs an action KIND the engine's
      action set genuinely lacks (VOLUME / SWAP). DEFER is *excluded* here: the engine HAS a DEFER
      action, so oracle-DEFER is not an action-space gap (it is captured by precision/recall below).
      Expected 0.0 with the current simulator (no VOLUME/SWAP optimal).
    * ``oracle_defer_rate`` / ``pred_defer_rate`` — share of decisions the oracle / the recommender
      defers.
    * ``defer_precision`` / ``defer_recall`` — of the recommender's defers, the fraction the oracle
      also defers (precision); of the oracle's defers, the fraction the recommender catches (recall).
      ``nan`` when the relevant denominator is 0.

    Args:
        pred_values:    recommender action values, in decision order.
        pred_kinds:     recommender action kinds (KEEP|REDUCE|DEFER|SWAP|VOLUME…), same order.
        optimal_values: oracle action values, same order.
        optimal_kinds:  oracle action kinds, same order.

    Returns:
        Dict of breakdown metrics (counts, rates, regret split by cause, defer precision/recall).
    """
    n = len(pred_values)
    if n == 0:
        return {
            "n": 0.0, "mean_regret": 0.0,
            "regret_from_kind": 0.0, "regret_from_magnitude": 0.0,
            "kind_error_rate": 0.0, "magnitude_error_rate": 0.0, "exact_rate": 0.0,
            "pred_defer_rate": 0.0, "oracle_defer_rate": 0.0,
            "oracle_requires_volume_or_swap": 0.0,
            "defer_precision": float("nan"), "defer_recall": float("nan"),
        }

    total_regret = 0.0
    regret_kind = 0.0
    regret_mag = 0.0
    n_kind_err = 0
    n_mag_err = 0
    n_exact = 0
    n_pred_defer = 0
    n_oracle_defer = 0
    n_oracle_volume_swap = 0
    defer_tp = defer_fp = defer_fn = 0

    for pv, pk, ov, ok in zip(pred_values, pred_kinds, optimal_values, optimal_kinds):
        r = abs(pv - ov)
        total_regret += r

        pk_eff = _value_kind(pv)
        ok_eff = _value_kind(ov)

        pred_defer = pk_eff == "DEFER"
        oracle_defer = ok_eff == "DEFER"
        if pred_defer:
            n_pred_defer += 1
        if oracle_defer:
            n_oracle_defer += 1
        if pred_defer and oracle_defer:
            defer_tp += 1
        elif pred_defer and not oracle_defer:
            defer_fp += 1
        elif (not pred_defer) and oracle_defer:
            defer_fn += 1
        # Genuinely-missing actions: the engine HAS defer, so only VOLUME/SWAP count as a gap.
        if str(ok).upper() in {"SWAP", "VOLUME"}:
            n_oracle_volume_swap += 1

        if pv == ov:
            n_exact += 1
        elif pk_eff != ok_eff:
            n_kind_err += 1
            regret_kind += r
        else:
            # same effective kind (both REDUCE) but different magnitude bucket
            n_mag_err += 1
            regret_mag += r

    defer_precision = defer_tp / (defer_tp + defer_fp) if (defer_tp + defer_fp) else float("nan")
    defer_recall = defer_tp / (defer_tp + defer_fn) if (defer_tp + defer_fn) else float("nan")

    return {
        "n": float(n),
        "mean_regret": total_regret / n,
        "regret_from_kind": regret_kind / n,
        "regret_from_magnitude": regret_mag / n,
        "kind_error_rate": n_kind_err / n,
        "magnitude_error_rate": n_mag_err / n,
        "exact_rate": n_exact / n,
        "pred_defer_rate": n_pred_defer / n,
        "oracle_defer_rate": n_oracle_defer / n,
        "oracle_requires_volume_or_swap": n_oracle_volume_swap / n,
        "defer_precision": defer_precision,
        "defer_recall": defer_recall,
    }


# ---------------------------------------------------------------------------
# Data-efficiency metric
# ---------------------------------------------------------------------------

def learning_curve_auc(
    n_obs_list: List[int],
    scores_list: List[float],
) -> float:
    """Normalised area under the learning curve.

    Args:
        n_obs_list: increasing list of observation counts.
        scores_list: performance (faithfulness / agreement) at each count; higher is better.

    Returns:
        AUC normalised to [0,1] (trapezoidal integration over [n_min, n_max]).
    """
    if len(n_obs_list) < 2:
        return scores_list[0] if scores_list else 0.0
    n_min, n_max = n_obs_list[0], n_obs_list[-1]
    if n_max == n_min:
        return scores_list[-1]
    total = 0.0
    for i in range(len(n_obs_list) - 1):
        dx = n_obs_list[i + 1] - n_obs_list[i]
        avg_y = (scores_list[i] + scores_list[i + 1]) / 2.0
        total += dx * avg_y
    return total / (n_max - n_min)


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def _fmt_metric(val: Any) -> str:
    """Format a metric value: floats to 4dp (N/A for NaN), strings (e.g. role) verbatim."""
    if isinstance(val, float):
        return "N/A" if math.isnan(val) else f"{val:.4f}"
    return str(val)


def summarise_results(
    engine_metrics: Dict[str, float],
    baseline_metrics: Dict[str, Any],
) -> str:
    """Produce a human-readable text summary of eval results.

    Args:
        engine_metrics: faithfulness_metrics() output for the engine.
        baseline_metrics: mapping baseline_name → faithfulness_metrics() output.

    Returns:
        Multi-line string suitable for a results file or CHECKPOINT_LOG entry.
    """
    lines = [
        "=== EVAL RESULTS ===",
        "",
        "Glass-box engine faithfulness:",
    ]
    for key, val in sorted(engine_metrics.items()):
        lines.append(f"  {key}: {_fmt_metric(val)}")

    for bname, bmetrics in sorted(baseline_metrics.items()):
        lines.append(f"\nBaseline ({bname}) faithfulness:")
        for key, val in sorted(bmetrics.items()):
            lines.append(f"  {key}: {_fmt_metric(val)}")

    lines.append("")
    lines.append("Expected outcome: engine Spearman/Kendall > baseline (SHAP is post-hoc).")
    return "\n".join(lines)
