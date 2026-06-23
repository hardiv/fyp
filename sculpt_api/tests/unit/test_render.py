from sculpt_api.engine.render import group_phrase, render_explanation


def test_render_uses_only_trace_factors() -> None:
    explanation = {
        "contributions": [
            {
                "factor": "f_legs",
                "role": "FATIGUE",
                "voice": "SOFT_POLICY",
                "signed_magnitude": 0.4,
                "phrase": "legs fatigue is elevated",
            }
        ],
        "discarded": [],
        "decisive_voice": "SOFT_POLICY",
    }

    text = render_explanation(explanation, "REDUCE")

    assert "legs fatigue" in text
    assert "HRV" not in text


def test_increase_renders_progression_message_with_headroom() -> None:
    """An INCREASE ("go harder") renders the progression message naming the binding muscle's headroom
    (read off the computation), NOT a per-muscle REDUCE phrase. No belief internals (#10)."""
    text = render_explanation(
        {"contributions": [], "discarded": [], "decisive_voice": "SOFT_POLICY"},
        "INCREASE",
        {"progression": True, "binding_muscle": "back", "binding_readiness": 0.64, "binding_demand": 0.55},
    )
    assert "increased to keep progressing" in text
    assert "back" in text and "64%" in text and "55%" in text
    for leak in ("variance", "run-length", "posterior", "covariance"):
        assert leak not in text.lower()


def test_increase_without_binding_meta_still_renders_progression() -> None:
    text = render_explanation(
        {"contributions": [], "discarded": [], "decisive_voice": "SOFT_POLICY"}, "INCREASE", None
    )
    assert "increased to keep progressing" in text
    assert "fatigue" not in text.lower()


def test_single_factor_uses_single_driver_phrasing() -> None:
    """One cited atom → the single-driver phrasing (no 'combination' wording)."""
    explanation = {
        "contributions": [
            {"factor": "fatigue_group", "role": "FATIGUE", "voice": "SOFT_POLICY",
             "signed_magnitude": 0.06, "phrase": "fatigue is elevated across legs and glutes"}
        ],
        "discarded": [],
        "decisive_voice": "SOFT_POLICY",
    }
    text = render_explanation(explanation, "REDUCE")
    assert text == "Adjustment selected because fatigue is elevated across legs and glutes."
    assert "combination" not in text


def test_multi_factor_mss_uses_honest_combination_phrasing() -> None:
    """C-MSS: a diffuse decision cited as several atoms is phrased as a combination with no single
    factor decisive (ERASER sufficiency) — not as if one driver dominated. No #10 belief leaks."""
    explanation = {
        "contributions": [
            {"factor": "fatigue_group", "role": "FATIGUE", "voice": "SOFT_POLICY",
             "signed_magnitude": 0.031, "phrase": "fatigue is elevated across legs, glutes and core"},
            {"factor": "sleep_group", "role": "DEVIATION", "voice": "SOFT_POLICY",
             "signed_magnitude": 0.031, "phrase": "sleep and HRV recovery markers were both below baseline"},
        ],
        "discarded": [],
        "decisive_voice": "SOFT_POLICY",
    }
    text = render_explanation(explanation, "REDUCE")
    # Bug-4 fix: affirmative phrasing — the factors *together account for* the recommendation —
    # instead of the old apologetic "no single factor decisive" lead (weak/unconfident UX).
    assert "combination of factors together account for it" in text
    assert "no single factor decisive" not in text
    assert "fatigue is elevated across legs, glutes and core" in text
    assert "sleep and HRV recovery markers were both below baseline" in text
    for leak in ("variance", "gain", "run-length", "posterior", "covariance"):
        assert leak not in text.lower()


def test_group_phrase_names_dominant_members_and_caps_list() -> None:
    """fatigue_group phrase names the dominant tier honestly, capped with 'and N more' (R9)."""
    factors = {"f_legs": 0.82, "f_glutes": 0.80, "f_back": 0.79, "f_core": 0.10}
    role, phrase = group_phrase(
        "fatigue_group",
        ["f_legs", "f_glutes", "f_back", "f_core"],
        factors,
        fatigue_by_muscle={},
        config={},
    )
    assert role == "FATIGUE"
    # core is far below the dominant tier (< half the max) so it is not named.
    assert "legs" in phrase and "glutes" in phrase and "back" in phrase
    assert "core" not in phrase


def test_group_phrase_caps_named_members() -> None:
    """More than three dominant members collapse to 'and N more' (readability)."""
    factors = {f"f_m{i}": 0.80 for i in range(5)}
    _, phrase = group_phrase(
        "fatigue_group", list(factors), factors, fatigue_by_muscle={}, config={}
    )
    assert "and 2 more" in phrase


def test_group_phrase_surfaces_no_belief_internals() -> None:
    """#10: the group phrase carries no variances/gains/run-length internals."""
    factors = {"f_legs": 0.82, "f_glutes": 0.80}
    _, phrase = group_phrase(
        "fatigue_group", ["f_legs", "f_glutes"], factors, fatigue_by_muscle={}, config={}
    )
    for leak in ("variance", "gain", "run-length", "posterior", "covariance"):
        assert leak not in phrase.lower()
