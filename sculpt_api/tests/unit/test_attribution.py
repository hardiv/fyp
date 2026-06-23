"""Attribution tests — C0–C2 counterfactual tests + C5 Shapley tests."""

from __future__ import annotations

import math

import pytest

from sculpt_api.engine.attribution import (
    _counterfactual_baseline,
    _exact_shapley,
    _group_shapley,
    _utility,
    compute_counterfactual_deltas,
    compute_shapley_attribution,
)
from sculpt_api.kb.config import get_config


def test_largest_counterfactual_delta_ranks_first() -> None:
    config = get_config()
    explanation = compute_counterfactual_deltas(
        demand={"legs": 0.7},
        deltas={"delta_sleep": 0.1, "delta_hrv": 0.05},
        fatigue_by_muscle={"legs": 0.95},
        raw={"sleep_hours": 6.0, "sleep_need_hours": 7.5, "hrv": 50.0, "hrv_baseline": 60.0},
        guardrail_meta={"guardrail": False},
        action={"kind": "REDUCE", "axis": "INTENSITY", "magnitude": "MODERATE", "value": -0.2},
        config=config,
    )

    assert explanation["contributions"][0]["factor"] == "f_legs"


def test_guardrail_is_decisive_and_soft_drivers_demoted() -> None:
    config = get_config()
    explanation = compute_counterfactual_deltas(
        demand={"legs": 0.2},
        deltas={"delta_sleep": 0.5, "delta_hrv": 0.2},
        fatigue_by_muscle={"legs": 0.95},
        raw={"sleep_hours": 5.0, "sleep_need_hours": 7.5, "hrv": 45.0, "hrv_baseline": 60.0},
        guardrail_meta={"guardrail": True},
        action={"kind": "REDUCE", "axis": "INTENSITY", "magnitude": "SIGNIFICANT", "value": -0.35},
        config=config,
    )

    assert explanation["decisive_voice"] == "HARD_CONSTRAINT"
    assert explanation["contributions"][0]["factor"] == "guardrail:overload_risk"
    assert all(
        not row["factor"].startswith("delta_") for row in explanation["contributions"][1:]
    )


# ---------------------------------------------------------------------------
# C5 — Exact/Group Shapley tests
# ---------------------------------------------------------------------------

def _cfg():
    return get_config()


def _demand_single():
    return {"legs": 0.8}


def _demand_two():
    return {"legs": 0.8, "chest": 0.6}


class TestEfficiency:
    """Shapley efficiency axiom: Σϕ_k == ν(Φ) − ν(∅)."""

    def test_efficiency_two_factors(self):
        config = _cfg()
        demand = _demand_single()
        factors = {"delta_sleep": 0.4, "f_legs": 0.5}

        phi = _exact_shapley(factors, demand, config)
        nu_full  = _utility(factors=factors, demand=demand, config=config)
        nu_empty = _utility(factors={k: 0.0 for k in factors}, demand=demand, config=config)

        assert abs(sum(phi.values()) - (nu_full - nu_empty)) < 1e-10

    def test_efficiency_four_factors(self):
        config = _cfg()
        demand = _demand_two()
        factors = {"delta_sleep": 0.3, "delta_hrv": 0.2, "f_legs": 0.4, "f_chest": 0.3}

        phi = _exact_shapley(factors, demand, config)
        nu_full  = _utility(factors=factors, demand=demand, config=config)
        nu_empty = _utility(factors={k: 0.0 for k in factors}, demand=demand, config=config)

        assert abs(sum(phi.values()) - (nu_full - nu_empty)) < 1e-10

    def test_group_shapley_efficiency(self):
        config = _cfg()
        demand = _demand_two()
        factors = {"delta_sleep": 0.3, "delta_hrv": 0.2, "f_legs": 0.4, "f_chest": 0.3}

        phi = _group_shapley(factors, demand, config)
        nu_full  = _utility(factors=factors, demand=demand, config=config)
        nu_empty = _utility(factors={k: 0.0 for k in factors}, demand=demand, config=config)

        assert abs(sum(phi.values()) - (nu_full - nu_empty)) < 1e-6


class TestSymmetry:
    """Tied factors receive equal Shapley values."""

    def test_symmetric_muscles_equal_shapley(self):
        config = _cfg()
        demand = {"legs": 0.6, "chest": 0.6}
        factors = {"delta_sleep": 0.2, "f_legs": 0.5, "f_chest": 0.5}

        phi = _exact_shapley(factors, demand, config)
        assert abs(phi["f_legs"] - phi["f_chest"]) < 1e-10


class TestIndependentAgreement:
    """Shapley ≈ LOO when factors are independent (one factor is zero → no interaction)."""

    def test_zero_fatigue_shapley_equals_loo(self):
        config = _cfg()
        demand = {"legs": 0.5}
        factors = {"delta_sleep": 0.3, "f_legs": 0.0}

        phi = _exact_shapley(factors, demand, config)
        loo = _counterfactual_baseline(factors=factors, demand=demand, config=config)

        assert abs(phi["delta_sleep"] - loo["delta_sleep"]) < 1e-6


class TestInteractionDivergence:
    """Under interaction, Shapley and LOO differ (super-additive region)."""

    def test_high_stress_factors_are_finite(self):
        """Two interacting high-stress factors; Shapley still satisfies efficiency."""
        config = _cfg()
        demand = {"legs": 0.9}
        factors = {"delta_sleep": 0.7, "f_legs": 0.8}

        phi = _exact_shapley(factors, demand, config)
        loo = _counterfactual_baseline(factors=factors, demand=demand, config=config)

        nu_full  = _utility(factors=factors, demand=demand, config=config)
        nu_empty = _utility(factors={k: 0.0 for k in factors}, demand=demand, config=config)
        assert abs(sum(phi.values()) - (nu_full - nu_empty)) < 1e-10

        assert math.isfinite(sum(loo.values()))
        assert len(phi) == len(loo) == 2


class TestGuardrailDominance:
    """Fired guardrail → guardrail factor dominates Φ (decisive voice)."""

    def test_guardrail_factor_dominates(self):
        config = _cfg()
        result = compute_shapley_attribution(
            demand={"legs": 0.9},
            deltas={"delta_sleep": 0.3},
            fatigue_by_muscle={"legs": 0.8},
            raw={"sleep_hours": 6.0, "sleep_need_hours": 8.0},
            guardrail_meta={"guardrail": True},
            action={"kind": "REDUCE", "magnitude": "SIGNIFICANT", "value": -0.35},
            config=config,
        )
        assert result["decisive_voice"] == "HARD_CONSTRAINT"
        assert len(result["contributions"]) == 1
        assert result["contributions"][0]["factor"] == "guardrail:overload_risk"
        assert result["contributions"][0]["signed_magnitude"] == 1.0

    def test_no_guardrail_soft_policy(self):
        config = _cfg()
        result = compute_shapley_attribution(
            demand={"legs": 0.5},
            deltas={"delta_sleep": 0.2},
            fatigue_by_muscle={"legs": 0.3},
            raw={"sleep_hours": 7.0, "sleep_need_hours": 8.0},
            guardrail_meta={},
            action={"kind": "REDUCE", "magnitude": "SLIGHT", "value": -0.1},
            config=config,
        )
        assert result["decisive_voice"] == "SOFT_POLICY"


# ---------------------------------------------------------------------------
# C-CITE — group-level citation (R9 / Bosschieter §16)
# ---------------------------------------------------------------------------

class TestGroupLevelCitation:
    """A correlated group is cited as ONE contribution on its COMBINED Shapley value.

    Regression guard for the C-CITE bug: under uniform fatigue across many muscles the big
    group contribution was split proportionally back to each muscle and every per-muscle share
    fell below ``citation_threshold`` — so the flagship fatigued case cited nothing. The fix
    cites at the group (atom) level: combined |Shapley| clears the bar, members are the
    proportional breakdown surfaced under ``discarded``.
    """

    def _uniform_fatigue_reduce(self):
        # Two demanded leg-lift muscles, both deeply fatigued (fully observed) — the bug scenario.
        return compute_shapley_attribution(
            demand={"legs": 0.20, "glutes": 0.10},
            deltas={"delta_sleep": 0.3, "delta_hrv": 0.2},
            fatigue_by_muscle={"legs": 0.82, "glutes": 0.80},
            raw={"sleep_hours": 5.5, "sleep_need_hours": 7.5, "hrv": 45.0, "hrv_baseline": 65.0},
            guardrail_meta={},
            action={"kind": "REDUCE", "magnitude": "MODERATE", "value": -0.2},
            config=_cfg(),
        )

    def test_fatigue_group_cited_when_combined_clears_threshold(self):
        result = self._uniform_fatigue_reduce()
        cited = {row["factor"] for row in result["contributions"]}
        assert "fatigue_group" in cited, (
            "uniform fatigue across muscles must be cited as a group (split-then-filter bug)"
        )
        # And NOT lowered to noise: only the group (and any genuinely above-threshold singleton).
        assert all(row["voice"] == "SOFT_POLICY" for row in result["contributions"])

    def test_group_magnitude_equals_combined_shapley_not_fabricated(self):
        """Faithful by construction: the cited group magnitude == the combined group Shapley.

        The proportional per-member splits land in ``discarded`` and sum exactly to the group's
        combined value — so equality to that sum proves the magnitude is read from the
        computation, not invented.
        """
        result = self._uniform_fatigue_reduce()
        group = next(r for r in result["contributions"] if r["factor"] == "fatigue_group")
        member_share_sum = sum(
            r["signed_magnitude"] for r in result["discarded"] if r["factor"].startswith("f_")
        )
        # (equality up to 6-dp rounding of each share — read off the computation, not invented)
        assert group["signed_magnitude"] == pytest.approx(member_share_sum, abs=1e-5)
        # C-MSS: the group survives the noise floor and is the cited minimal-sufficient set here.
        assert abs(group["signed_magnitude"]) >= _cfg()["citation_noise_floor"]

    def test_members_cited_only_via_group_not_individually(self):
        """C-MSS preserves C-CITE grouping: the correlated fatigue is cited as ONE group atom; the
        per-muscle shares appear only in the discarded breakdown, never as standalone citations, and
        no single member dominates the group (the combined value is a genuine aggregate).

        (Updated from the C-CITE ``test_each_member_share_is_individually_subthreshold``: there is no
        longer a per-atom dominance bar — citation is the coverage-based MSS over group atoms.)
        """
        result = self._uniform_fatigue_reduce()
        cited = {r["factor"] for r in result["contributions"]}
        assert "fatigue_group" in cited
        assert not any(f.startswith("f_") for f in cited), "muscles must not be cited individually"
        group = next(r for r in result["contributions"] if r["factor"] == "fatigue_group")
        member_shares = [
            abs(r["signed_magnitude"]) for r in result["discarded"] if r["factor"].startswith("f_")
        ]
        assert member_shares, "members must appear in the discarded breakdown"
        assert all(s < abs(group["signed_magnitude"]) for s in member_shares)

    def test_group_phrase_names_dominant_muscles(self):
        result = self._uniform_fatigue_reduce()
        group = next(r for r in result["contributions"] if r["factor"] == "fatigue_group")
        assert "legs" in group["phrase"] and "glutes" in group["phrase"]
        assert group["role"] == "FATIGUE"

    def test_singleton_fatigue_cited_by_name_unchanged(self):
        """A single-muscle demand is NOT grouped — the singleton factor is cited as before."""
        result = compute_shapley_attribution(
            demand={"legs": 0.9},
            deltas={"delta_sleep": 0.1},
            fatigue_by_muscle={"legs": 0.95},
            raw={"sleep_hours": 6.0, "sleep_need_hours": 7.5},
            guardrail_meta={},
            action={"kind": "REDUCE", "magnitude": "SIGNIFICANT", "value": -0.35},
            config=_cfg(),
        )
        cited = {row["factor"] for row in result["contributions"]}
        assert "f_legs" in cited
        assert "fatigue_group" not in cited

    def test_low_single_demand_cites_nothing(self):
        """Plank-like low single-muscle demand stays sub-threshold (no group, no noise cited)."""
        result = compute_shapley_attribution(
            demand={"core": 0.06},
            deltas={"delta_sleep": 0.05},
            fatigue_by_muscle={"core": 0.3},
            raw={"sleep_hours": 7.5, "sleep_need_hours": 7.5},
            guardrail_meta={},
            action={"kind": "KEEP", "magnitude": "NONE", "value": 0.0},
            config=_cfg(),
        )
        assert result["contributions"] == []
