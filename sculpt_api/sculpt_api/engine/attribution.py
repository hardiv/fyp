"""Exact Shapley attribution (Part II §1.10–§1.11 / DESIGN_REFERENCE §3.4 locked #3).

Replaces the leave-one-out counterfactual placeholder with exact Shapley values over the
dominant factor set Φ (tractable since |Φ| < 10).

Group-Shapley is applied for correlated factor groups:
  * ``sleep_group``:   ``delta_sleep`` + ``delta_hrv``  (both reflect recovery quality)
  * ``fatigue_group``: all ``f_{muscle}`` keys          (per-muscle fatigues share variance)

Citation is decided at the **group (atom) level** (R9 / Bosschieter §16): a correlated group is
cited as a single faithful contribution. The proportional per-member split is retained only as the
``discarded`` audit-trail breakdown and for the efficiency-axiom tests (NOT for the citation
decision; split-then-filter was the C-CITE bug that cited nothing on the flagship fatigued case).

The *selection* over those atoms is the **minimal-sufficient-set (MSS)** rule (C-MSS, DeYoung et al.
ERASER sufficiency §16): rank atoms by ``|combined Shapley|``, drop those below an absolute noise
floor ``citation_noise_floor`` (ε), then cite the smallest prefix whose cumulative ``|Shapley|``
reaches ``citation_coverage`` (τ_cov) of the surviving mass. This replaces the prior per-atom
dominance threshold, which left a genuinely *diffuse* decision (several real but individually
sub-threshold drivers) with NOTHING cited. If no atom survives ε the decision is genuinely empty and
cites nothing. MSS is a pure selection over the already-computed φ — it never alters φ (faithful by
construction), is decision-neutral, and leaves the full-vector faithfulness metrics untouched.

The decisive-voice rule is preserved: a fired guardrail saturates ν and its Shapley value
dominates Φ by construction (no other factor can contribute when the guardrail is active).

The counterfactual leave-one-out baseline is retained as ``_counterfactual_baseline`` for
comparison and is tested in ``test_attribution.py``.

Method citations (§16):
  Shapley (1953) — exact axiom-satisfying value.
  Lundberg & Lee 2017 (SHAP, R7 §16) — SHAP as special case of Shapley.
  Bosschieter et al. (§16) — group-Shapley for correlated features.
  Locked decision #3 (DESIGN_REFERENCE §12) — Shapley is the attribution method.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

from sculpt_api.engine.bodystate import compute_systemic_recovery_from_deltas
from sculpt_api.engine.readiness import (
    compute_readiness,
    luteal_readiness_factor,
    systemic_readiness_default,
)
from sculpt_api.engine.render import group_phrase


def _utility(
    *,
    factors: Mapping[str, float],
    demand: Mapping[str, float],
    config: Mapping[str, Any],
    coeffs: Optional[Mapping[str, Any]] = None,
) -> float:
    """ν(S): dominant projected mismatch under factor set S.

    Factors not included in S are implicitly set to 0.0 by the caller before this call.
    ``coeffs`` carries the sign-clamped, cycle-modulated R(t) weights (C10) so the attribution
    utility reproduces the live R(t) exactly.
    """
    deltas = {
        name: float(value)
        for name, value in factors.items()
        if name.startswith("delta_")
    }
    systemic = compute_systemic_recovery_from_deltas(deltas, config, coeffs)
    fatigue_by_muscle = {
        name[2:]: float(value)
        for name, value in factors.items()
        if name.startswith("f_")
    }
    # ``cycle_phase`` is a first-class factor (R4 luteal h_phase): its value in the coalition is the
    # cycle_fraction when active and 0.0 when the coalition excludes it. h_phase only applies while it
    # is in the set, so its Shapley value isolates the luteal phase's marginal effect on readiness —
    # letting the explanation cite "luteal phase" as a driver of a REDUCE/DEFER (Bug-3 fix).
    cf = factors.get("cycle_phase")
    cycle_fraction = float(cf) if cf else None
    # Honour the calibrated readiness_scale so the attribution utility reproduces the SAME readiness
    # the decision used (faithful explanation = projection of the actual computation, invariant 2).
    scale = float(config.get("readiness_scale", 1.0))
    readiness_by_muscle, _ = compute_readiness(
        systemic, fatigue_by_muscle, demand.keys(),
        readiness_scale=scale, cycle_fraction=cycle_fraction,
    )
    # A demanded muscle absent from S degrades to the systemic-recovery default (clamp(scale*R)),
    # the SAME graceful-degradation value decision.dominant_mismatch uses (C-READY) — so the
    # attribution utility reproduces the decision's readiness exactly (faithful by construction).
    default_readiness = systemic_readiness_default(systemic, scale, cycle_fraction)
    dominant = 0.0
    for muscle, demand_value in demand.items():
        readiness = readiness_by_muscle.get(muscle, default_readiness)
        mismatch = max(0.0, float(demand_value) - readiness)
        dominant = max(dominant, mismatch)
    return dominant


# ---------------------------------------------------------------------------
# Shapley helpers
# ---------------------------------------------------------------------------

def _factorial(n: int) -> int:
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result


def _shapley_weight(s: int, n: int) -> float:
    """Shapley marginal weight: s!(n−s−1)!/n!  (Shapley 1953)."""
    if n <= 0:
        return 1.0
    return _factorial(s) * _factorial(n - s - 1) / _factorial(n)


def _utility_coalition(
    keys: List[str],
    mask: int,
    factors: Mapping[str, float],
    demand: Mapping[str, float],
    config: Mapping[str, Any],
    coeffs: Optional[Mapping[str, Any]] = None,
) -> float:
    """Evaluate ν(S) where S = {keys[i] : bit i of mask is set}."""
    f = {k: (float(factors[k]) if (mask >> i) & 1 else 0.0) for i, k in enumerate(keys)}
    return _utility(factors=f, demand=demand, config=config, coeffs=coeffs)


def _exact_shapley(
    factors: Dict[str, float],
    demand: Mapping[str, float],
    config: Mapping[str, Any],
    coeffs: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    """Exact Shapley values over all factors in ``factors`` (|factors| < 10 required).

    Enumerates 2^|Φ| coalitions.  Satisfies efficiency, symmetry, and dummy axioms exactly.
    Returns dict mapping factor_name → ϕ_k.

    Method citation: Shapley (1953), Lundberg & Lee 2017 §16 R7.
    """
    keys = sorted(factors.keys())
    n = len(keys)
    phi: Dict[str, float] = {k: 0.0 for k in keys}

    for mask in range(1 << n):
        s = bin(mask).count("1")
        nu_S = _utility_coalition(keys, mask, factors, demand, config, coeffs)
        for j in range(n):
            if (mask >> j) & 1:
                continue  # j already in S
            mask_plus = mask | (1 << j)
            nu_S_plus = _utility_coalition(keys, mask_plus, factors, demand, config, coeffs)
            w = _shapley_weight(s, n)
            phi[keys[j]] += w * (nu_S_plus - nu_S)

    return phi


# ---------------------------------------------------------------------------
# Group-Shapley
# ---------------------------------------------------------------------------

_SLEEP_GROUP = "sleep_group"
_FATIGUE_GROUP = "fatigue_group"


def _build_groups(factors: Dict[str, float]) -> Dict[str, List[str]]:
    """Build correlated factor groups from the active factor keys.

    Groups:
      * sleep_group   — delta_sleep + delta_hrv (both reflect recovery quality)
      * fatigue_group — all f_{muscle} keys (per-muscle fatigues share variance)
    """
    sleep_members = [k for k in ["delta_sleep", "delta_hrv"] if k in factors]
    fatigue_members = [k for k in sorted(factors) if k.startswith("f_")]
    groups: Dict[str, List[str]] = {}
    if len(sleep_members) > 1:
        groups[_SLEEP_GROUP] = sleep_members
    if len(fatigue_members) > 1:
        groups[_FATIGUE_GROUP] = fatigue_members
    assigned = {k for members in groups.values() for k in members}
    for k in sorted(factors):
        if k not in assigned:
            groups[k] = [k]
    return groups


def _group_shapley_atoms(
    factors: Dict[str, float],
    demand: Mapping[str, float],
    config: Mapping[str, Any],
    coeffs: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """Atom-level group-Shapley (Bosschieter et al. §16, DESIGN_REFERENCE §15 R9).

    Runs exact Shapley with each correlated group treated as a single *atom* (an
    indivisible coalition member), returning the group's **combined** Shapley value
    keyed by atom name, plus the atom→members map.

    Citing at this atom level — rather than splitting the combined value back to members
    and filtering each share (the bug C-CITE fixes) — is the whole point of R9 grouping:
    correlated per-muscle fatigues that are each individually sub-threshold can still be
    jointly decisive, and are cited as one faithful group contribution.
    """
    groups = _build_groups(factors)
    atom_names = sorted(groups.keys())
    atom_members: Dict[str, List[str]] = groups

    def _atom_utility(active_atoms: List[str]) -> float:
        f: Dict[str, float] = {}
        for atom in active_atoms:
            for m in atom_members[atom]:
                f[m] = float(factors[m])
        full_f = {k: f.get(k, 0.0) for k in factors}
        return _utility(factors=full_f, demand=demand, config=config, coeffs=coeffs)

    n_atoms = len(atom_names)
    phi_atoms: Dict[str, float] = {a: 0.0 for a in atom_names}

    for mask in range(1 << n_atoms):
        S = [atom_names[i] for i in range(n_atoms) if (mask >> i) & 1]
        nu_S = _atom_utility(S)
        s = len(S)
        for j in range(n_atoms):
            if (mask >> j) & 1:
                continue
            S_plus = S + [atom_names[j]]
            nu_S_plus = _atom_utility(S_plus)
            w = _shapley_weight(s, n_atoms)
            phi_atoms[atom_names[j]] += w * (nu_S_plus - nu_S)

    return phi_atoms, atom_members


def _split_group_value(
    group_phi: float, members: List[str], factors: Mapping[str, float]
) -> Dict[str, float]:
    """Split a group's combined Shapley value proportionally to member |magnitude|.

    Conservative (the splits sum exactly to ``group_phi``). Retained for the per-factor
    breakdown surfaced under ``discarded`` and for the efficiency-axiom tests; it is NOT
    used for the citation decision (that is taken on the combined value — see R9 above).
    """
    if len(members) == 1:
        return {members[0]: group_phi}
    total_abs = sum(abs(float(factors[m])) for m in members)
    if total_abs == 0.0:
        return {m: group_phi / len(members) for m in members}
    return {m: group_phi * abs(float(factors[m])) / total_abs for m in members}


def _group_shapley(
    factors: Dict[str, float],
    demand: Mapping[str, float],
    config: Mapping[str, Any],
    coeffs: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    """Per-member group-Shapley: atom values split back proportionally (Bosschieter §16).

    The combined atom value is the faithful citation magnitude (see ``_group_shapley_atoms``);
    this per-member view is the proportional breakdown, used for the ``discarded`` audit trail
    and the efficiency-axiom tests (Σ over members == ν(Φ) − ν(∅)).
    """
    phi_atoms, atom_members = _group_shapley_atoms(factors, demand, config, coeffs)
    phi: Dict[str, float] = {}
    for atom, group_phi in phi_atoms.items():
        phi.update(_split_group_value(group_phi, atom_members[atom], factors))
    return phi


# ---------------------------------------------------------------------------
# Counterfactual leave-one-out baseline (retained for comparison)
# ---------------------------------------------------------------------------

def _counterfactual_baseline(
    *,
    factors: Dict[str, float],
    demand: Mapping[str, float],
    config: Mapping[str, Any],
) -> Dict[str, float]:
    """Counterfactual leave-one-out attribution ν(Φ) − ν(Φ\\{k}).

    Retained as a documented comparison baseline.  When factors are independent,
    Shapley and LOO agree; under interaction they diverge (tested in test_attribution.py).
    """
    keys = sorted(factors.keys())
    n = len(keys)
    full = _utility_coalition(keys, (1 << n) - 1, factors, demand, config)
    loo: Dict[str, float] = {}
    for j, key_j in enumerate(keys):
        mask_without = ((1 << n) - 1) ^ (1 << j)
        loo[key_j] = full - _utility_coalition(keys, mask_without, factors, demand, config)
    return loo


# ---------------------------------------------------------------------------
# Phrase builders
# ---------------------------------------------------------------------------

def _factor_phrase(
    name: str,
    raw: Mapping[str, Any],
    fatigue_by_muscle: Mapping[str, float],
    config: Mapping[str, Any],
) -> Tuple[str, str]:
    """Return (role, phrase) for a named factor."""
    if name == "delta_sleep":
        phrase = (
            f"sleep was {raw.get('sleep_hours', 0.0):.1f} h against target "
            f"{raw.get('sleep_need_hours', config['sleep_need_default_hours']):.1f} h"
        )
        return "DEVIATION", phrase
    if name == "delta_hrv":
        phrase = (
            f"HRV was {raw.get('hrv', 0.0):.1f} ms against baseline "
            f"{raw.get('hrv_baseline', 0.0):.1f} ms"
        )
        return "DEVIATION", phrase
    if name == "delta_rhr":
        phrase = (
            f"resting HR was {raw.get('resting_hr', 0.0):.0f} bpm against baseline "
            f"{raw.get('rhr_baseline', 0.0):.0f} bpm"
        )
        return "DEVIATION", phrase
    if name == "delta_strain":
        phrase = f"prior-day strain was {raw.get('strain', 0.0):.1f}"
        return "DEVIATION", phrase
    if name == "delta_illness":
        phrase = f"body-temperature deviation was {raw.get('body_temp_dev', 0.0):.1f} °C"
        return "DEVIATION", phrase
    if name.startswith("f_"):
        muscle = name[2:]
        phrase = (
            f"{muscle} fatigue was {fatigue_by_muscle.get(muscle, 0.0):.2f} against threshold "
            f"{config['fatigue_very_high']:.2f}"
        )
        return "FATIGUE", phrase
    if name == "cycle_phase":
        return "CYCLE", "you are in the luteal phase, which is lowering recovery readiness"
    return "FACTOR", str(name)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_shapley_attribution(
    *,
    demand: Mapping[str, float],
    deltas: Mapping[str, float],
    fatigue_by_muscle: Mapping[str, float],
    raw: Mapping[str, Any],
    guardrail_meta: Mapping[str, Any],
    action: Mapping[str, Any],
    config: Mapping[str, Any],
    coeffs: Optional[Mapping[str, Any]] = None,
    cycle_fraction: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute exact group-Shapley attribution for the recommended action (C5, locked #3).

    Guardrail fired → the guardrail factor dominates (decisive voice; ν saturated).
    Otherwise: group-Shapley over <10 dominant factors with sleep/HRV and fatigue groups.

    Returns dict with keys ``contributions``, ``discarded``, ``decisive_voice``
    (same schema as the old ``compute_counterfactual_deltas`` for pipeline compatibility).

    Method citations (§16): Shapley 1953; Lundberg & Lee 2017 R7; Bosschieter et al. group-Shapley.
    """
    if guardrail_meta.get("guardrail"):
        gname = guardrail_meta.get("guardrail_name", "overload_risk")
        phrase = (
            f"guardrail '{gname}' fired: demanded muscle fatigue "
            f"is at least {config['fatigue_very_high']:.2f} with high planned intensity"
        )
        return {
            "contributions": [
                {
                    "factor": f"guardrail:{gname}",
                    "role": "GATE",
                    "voice": "HARD_CONSTRAINT",
                    "signed_magnitude": 1.0,
                    "phrase": phrase,
                }
            ],
            "discarded": [],
            "decisive_voice": "HARD_CONSTRAINT",
        }

    # An INCREASE ("go harder") is driven by readiness HEADROOM, not by any demand>readiness mismatch
    # (the mismatch is ≤ 0, so a mismatch-based Shapley is identically zero). There is no protective
    # driver to cite; the render INCREASE template states the headroom reason from the action meta.
    if action.get("kind") == "INCREASE" or guardrail_meta.get("progression"):
        breakdown = sorted(
            (
                {"factor": f"f_{m}", "signed_magnitude": round(float(fatigue_by_muscle.get(m, 0.0)), 6)}
                for m in demand
            ),
            key=lambda r: (-abs(r["signed_magnitude"]), r["factor"]),
        )
        return {"contributions": [], "discarded": breakdown, "decisive_voice": "SOFT_POLICY"}

    # NB: a session DEFER keeps its full per-factor Shapley breakdown below (it faithfully attributes
    # WHY overall readiness is low — fatigue/cycle/sleep drivers — to the simulator's g, preserving the
    # faithfulness metrics). The deferral TEXT is handled separately in render.render_explanation,
    # which renders the dedicated DEFER message for a DEFER action rather than the per-muscle template.
    factors: Dict[str, float] = {"delta_sleep": float(deltas.get("delta_sleep", 0.0))}
    for name, value in deltas.items():
        if name.startswith("delta_") and name != "delta_sleep":
            factors[name] = float(value)
    for muscle in demand:
        factors[f"f_{muscle}"] = float(fatigue_by_muscle.get(muscle, 0.0))
    # Cycle phase enters Φ as its own factor only when it is actually trimming readiness (luteal:
    # h_phase < 1). Follicular / no-cycle ⇒ h_phase = 1 ⇒ a dummy factor (zero Shapley), so it is
    # omitted to keep Φ clean. Its value carries the cycle_fraction the utility reads for h_phase.
    if cycle_fraction is not None and luteal_readiness_factor(cycle_fraction) < 1.0:
        factors["cycle_phase"] = float(cycle_fraction)

    # Group-level Shapley (R9 / Bosschieter §16): the citation decision is taken on each atom's
    # COMBINED value, so a correlated group (e.g. fatigue across many muscles) is cited as one
    # faithful contribution. Splitting-then-filtering (the C-CITE bug) defeated the grouping.
    phi_atoms, atom_members = _group_shapley_atoms(factors, demand, config, coeffs)

    # Minimal-sufficient-set selection (C-MSS, DeYoung et al. ERASER sufficiency §16): rank atoms by
    # |combined Shapley|, drop those below the noise floor ε, then cite the smallest prefix whose
    # cumulative |Shapley| reaches τ_cov of the surviving mass. This replaces the per-atom dominance
    # bar that cited NOTHING on a diffuse decision (several real but individually small drivers). A
    # pure selection over the already-computed φ — faithful, decision-neutral, metric-neutral.
    noise_floor = float(config["citation_noise_floor"])
    coverage = float(config["citation_coverage"])

    ranked = sorted(phi_atoms.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
    surviving = [(atom, phi) for atom, phi in ranked if abs(phi) >= noise_floor]
    total_mass = sum(abs(phi) for _, phi in surviving)

    selected: List[Tuple[str, float]] = []
    if total_mass > noise_floor:  # else genuinely empty — no real drivers, cite nothing
        target = coverage * total_mass
        cumulative = 0.0
        for atom, phi in surviving:
            selected.append((atom, phi))
            cumulative += abs(phi)
            if cumulative >= target:
                break

    cited: List[Dict[str, Any]] = []
    cited_singletons: set[str] = set()
    for atom, group_phi in selected:
        members = atom_members[atom]
        if len(members) == 1:
            name = members[0]
            role, phrase = _factor_phrase(name, raw, fatigue_by_muscle, config)
            factor_label = name
            cited_singletons.add(name)
        else:
            role, phrase = group_phrase(atom, members, factors, fatigue_by_muscle, config)
            factor_label = atom
        cited.append({
            "factor": factor_label,
            "role": role,
            "voice": "SOFT_POLICY",
            "signed_magnitude": round(float(group_phi), 6),
            "phrase": phrase,
        })

    cited.sort(key=lambda row: (-abs(row["signed_magnitude"]), row["factor"]))

    # Per-factor breakdown for the audit trail: every individual factor not surfaced as its
    # own citation (i.e. grouped members, and sub-threshold singletons) is listed here with
    # its proportional share, so the full Φ remains inspectable behind the aggregate.
    per_member = {
        m: v
        for atom, group_phi in phi_atoms.items()
        for m, v in _split_group_value(group_phi, atom_members[atom], factors).items()
    }
    discarded = [
        {"factor": name, "signed_magnitude": round(float(phi_k), 6)}
        for name, phi_k in sorted(per_member.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
        if name not in cited_singletons
    ]
    return {
        "contributions": cited,
        "discarded": discarded,
        "decisive_voice": "SOFT_POLICY",
    }


# Back-compat alias: pipeline still imports compute_counterfactual_deltas
compute_counterfactual_deltas = compute_shapley_attribution
