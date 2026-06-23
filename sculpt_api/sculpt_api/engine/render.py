"""Implements Part II §1.12 deterministic template rendering from decision trace."""

from __future__ import annotations

from typing import List, Mapping, Tuple


# Maximum number of group members named explicitly before falling back to "and N more".
_MAX_NAMED_GROUP_MEMBERS = 3

_GUARDRAIL_PHRASES: dict[str, str] = {
    "overload_risk": (
        "Your muscles are at very high fatigue — loading them hard right now risks injury. "
        "Intensity has been reduced to a safe level."
    ),
}


def _join_names(names: List[str]) -> str:
    """Oxford-style join: [a] → "a"; [a,b] → "a and b"; [a,b,c] → "a, b and c"."""
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])} and {names[-1]}"


def group_phrase(
    group_name: str,
    members: List[str],
    factors: Mapping[str, float],
    fatigue_by_muscle: Mapping[str, float],
    config: Mapping[str, object],
) -> Tuple[str, str]:
    """(role, phrase) for a cited correlated-factor group (R9 / Bosschieter §16).

    Names the *dominant* members honestly — those whose individual magnitude is within the
    top tier of the group — so the aggregate citation stays faithful to what drove it. The
    citation *magnitude* is the group's combined Shapley value (read off the computation by
    the caller); this phrase only labels which members dominate it. No variances, gains, or
    other belief internals are surfaced (DESIGN_REFERENCE §12 #10).
    """
    if group_name == "fatigue_group":
        ranked = sorted(members, key=lambda m: -abs(float(factors.get(m, 0.0))))
        max_abs = abs(float(factors.get(ranked[0], 0.0))) if ranked else 0.0
        # Dominant tier: members at least half the strongest member's magnitude.
        dominant = [m for m in ranked if abs(float(factors.get(m, 0.0))) >= 0.5 * max_abs] or ranked
        muscles = [m[2:] if m.startswith("f_") else m for m in dominant]
        named = muscles[:_MAX_NAMED_GROUP_MEMBERS]
        remainder = len(muscles) - len(named)
        joined = _join_names(named)
        if remainder > 0:
            joined = f"{joined} and {remainder} more"
        return "FATIGUE", f"fatigue is elevated across {joined}"

    if group_name == "sleep_group":
        return "DEVIATION", "sleep and HRV recovery markers were both below baseline"

    # Generic fallback (no other groups defined today).
    return "FACTOR", f"{group_name} contribution"


def render_explanation(
    explanation_payload: Mapping[str, object],
    action_kind: str,
    action_context: Mapping[str, object] | None = None,
) -> str:
    """Render concise, deterministic text from ranked contribution phrases only."""
    contributions = explanation_payload.get("contributions", [])
    # DEFER is a SESSION-level decision driven by overall readiness below the rest-day floor — NOT a
    # per-muscle intensity reduction. Render its dedicated message FIRST, before any contribution
    # phrases, so a deferral never borrows the muscle-fatigue REDUCE template (it must explain that
    # overall recovery is too low to train, not cite a single muscle as if intensity were trimmed).
    if action_kind == "DEFER":
        global_r = action_context.get("global_readiness") if action_context else None
        if global_r is not None:
            pct = round(float(global_r) * 100)
            return (
                f"Session deferred: overall readiness is {pct}% — "
                "below the rest-day threshold. Take a recovery day or switch to a "
                "very light active-recovery session."
            )
        return (
            "Session deferred: overall readiness is below the rest-day threshold. "
            "Take a recovery day."
        )
    # INCREASE ("go harder"): driven by readiness headroom, not a protective driver. State the real
    # reason — readiness comfortably exceeds demand — and name the muscle closest to its limit (read
    # off the computation, so it is faithful). No belief internals (#10).
    if action_kind == "INCREASE":
        binding = action_context.get("binding_muscle") if action_context else None
        if binding is not None:
            r = action_context.get("binding_readiness")
            d = action_context.get("binding_demand")
            if r is not None and d is not None:
                return (
                    "Readiness comfortably exceeds the planned demand, so intensity was increased to "
                    f"keep progressing. {binding} is closest to its limit at {round(float(r) * 100)}% "
                    f"readiness vs {round(float(d) * 100)}% demand."
                )
        return (
            "Readiness comfortably exceeds the planned demand — intensity was increased to keep "
            "progressing."
        )
    if not contributions:
        if action_kind == "KEEP":
            return "Plan remains unchanged — demand fits current readiness."
        return "Adjustment applied with no additional cited factors."

    phrases = [entry["phrase"] for entry in contributions]
    if explanation_payload.get("decisive_voice") == "HARD_CONSTRAINT":
        raw_phrase = phrases[0] if phrases else ""
        guardrail_name = None
        for entry in contributions:
            factor = entry.get("factor", "")
            if factor.startswith("guardrail:"):
                guardrail_name = factor.split(":", 1)[1]
                break
        friendly = _GUARDRAIL_PHRASES.get(guardrail_name or "", "")
        if friendly:
            return f"Safety limit applied: {friendly}"
        return f"Safety constraint applied: {raw_phrase}."
    if len(phrases) == 1:
        return f"Adjustment selected because {phrases[0]}."
    # Multi-factor minimal-sufficient set (C-MSS): a genuinely diffuse decision the cited atoms
    # jointly account for (ERASER sufficiency, §16). Phrase it affirmatively — these factors
    # *together* account for the recommendation — rather than apologetically leading with "no single
    # factor decisive", which reads as unconfident bad UX. Means/contributions only (#10).
    if len(phrases) == 2:
        joined = f"{phrases[0]} and {phrases[1]}"
    else:
        joined = f"{'; '.join(phrases[:-1])}; and {phrases[-1]}"
    return (
        f"Adjustment selected because a combination of factors together account for it: {joined}."
    )
