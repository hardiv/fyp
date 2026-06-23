"""C-READY — missing demanded muscle degrades gracefully end-to-end (Part II §1.7 A.6 / R4, §16).

Squat demands legs/glutes/core. When the muscle state carries no `core` entry, the engine must
NOT read core as 0 readiness (which fabricated a phantom mismatch and could force a REDUCE on
missing data, citing fatigue the muscle does not actually have). The missing channel must degrade
to the systemic recovery default, so a well-recovered athlete KEEPs and the explanation cites only
fatigue that is genuinely present.
"""

from __future__ import annotations

from sculpt_api.engine.pipeline import recommend
from sculpt_api.kb import DEFAULT_KB
from sculpt_api.kb.config import get_config

_WELL_RESTED = {
    "sleep_hours": 8.2,
    "sleep_need_hours": 7.5,
    "hrv": 70,
    "hrv_baseline": 60,
    "resting_hr": 52,
    "rhr_baseline": 54,
}

# Modest intensity: after the Bug-1 demand rescale (squat legs share 0.22→0.85) a high intensity
# pushes even a fresh muscle's demand toward the readiness ceiling. THIS test is about the absent
# *core* channel — so keep legs/glutes comfortably KEEP and check core fabricates no phantom mismatch.
_PLAN = [{"id": "set1", "exercise_id": "squat", "planned_intensity": 0.5}]


def test_recovered_athlete_with_missing_core_keeps_and_does_not_cite_core() -> None:
    config = get_config()
    # fatigue state carries legs/glutes only — core is genuinely absent (missing channel, A.6).
    user_state = {"fatigue_baseline": {"legs": 0.10, "glutes": 0.08}}
    result = recommend(
        user_state=user_state,
        plan=_PLAN,
        session_progress={"completed": []},
        kb=DEFAULT_KB,
        config=config,
        observations=_WELL_RESTED,
        user_id="u_missing_core",
        day=1,
    )
    suggestion = result.suggestions[0]
    # Graceful degradation: a well-recovered athlete is not pushed into a phantom REDUCE by the
    # absent core channel.
    assert suggestion.action.kind == "KEEP"
    # Honesty: no cited contribution may reference core fatigue (core has no fatigue in state).
    cited = [c.factor for c in suggestion.explanation.contributions]
    assert "f_core" not in cited
    # If core appears anywhere it is only in the audit trail (discarded) with ~zero magnitude.
    for row in suggestion.explanation.discarded:
        if row.factor == "f_core":
            assert abs(row.signed_magnitude) < 1e-6
