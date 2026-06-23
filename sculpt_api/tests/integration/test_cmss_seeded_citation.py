"""C-MSS acceptance — the minimal-sufficient-set citation rule on the seeded persona.

C-CITE fixed the split-then-filter bug so a uniformly-fatigued REDUCE cites its group. But the
absolute per-atom dominance bar (``citation_threshold = 0.05``) still left a genuinely *diffuse*
decision with NOTHING cited. C-MSS replaces the per-atom bar with a coverage-based minimal
sufficient set (DeYoung et al. ERASER sufficiency, DESIGN_REFERENCE §16): cite the smallest prefix
of group atoms, ranked by |combined Shapley|, whose cumulative |Shapley| mass reaches
``citation_coverage`` of the surviving total (atoms below ``citation_noise_floor`` dropped as noise
first). The cited magnitudes are the real combined Shapley values read off the computation — a pure
SELECTION rule, faithful by construction, decision-neutral, and full-vector-faithfulness-neutral.

PERSONA NOTE (post Bug-1/Bug-2): the original cases used the **under-recovered** persona (Sam). After
the safety-floor raise (Bug 2) Sam now correctly **DEFERs** every demanded session, so the REDUCE
citation cases move to the **in-cycle** persona (Lena), who REDUCEs (readiness above the floor). Her
diffuse case is especially apt: a low-margin plank REDUCE is driven jointly by her recovery markers
and her **core fatigue** — two equal sub-dominant atoms the MSS rule cites together.

CYCLE-SENSITIVITY NOTE (§7/R5 wiring): the seeded outcomes now train Lena's per-user cycle
sensitivity ``β_phase``, which converges well above the weak population prior. On her luteal,
sleep-deficit day this high sensitivity amplifies the sleep-deficit recovery cost (the recovery-axis
``m_phase`` modulation), so the cycle's effect manifests through the **sleep/recovery** markers
(``sleep_group``) rather than as the standalone direct readiness discount ``cycle_phase`` — which
remains present but falls just outside the coverage-based minimal set. The diffuse multi-factor
citation property the test verifies is unchanged; personalisation reshaped which two atoms dominate.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.api.seed import get_persona, seed_demo_users
from sculpt_api.api.store import reset_dynamic_state

INCYCLE = "u_seed_incycle"


def _reseed() -> None:
    reset_dynamic_state()
    seed_demo_users(force=True)


def _recommend_lift(client: TestClient, exercise_id: str, intensity: float) -> dict:
    persona = get_persona(INCYCLE)
    body = {
        "user_id": INCYCLE,
        "day": persona.next_day,
        "observations": persona.latest_observations,
        "plan": [
            {
                "id": "s1",
                "exercise_id": exercise_id,
                "planned_intensity": intensity,
                "planned_sets": 4,
                "planned_reps": 5,
            }
        ],
        "session_progress": {"completed": []},
    }
    resp = client.post("/v1/recommend", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["suggestions"][0]


def test_diffuse_plank_cites_minimal_sufficient_set() -> None:
    """plank@0.6: a low-margin REDUCE whose drivers are diffuse cites the MSS (recovery + core fatigue).

    Neither the ``sleep_group`` recovery markers nor the single-muscle ``f_core`` alone clears a
    per-atom dominance bar, but their cumulative mass is what restores feasibility, so the MSS rule
    cites BOTH with an honest multi-factor phrase — not a fabricated single-driver citation. With the
    §7 cycle-sensitivity wiring, Lena's learned high ``β_phase`` routes her luteal effect through the
    recovery markers (see the module CYCLE-SENSITIVITY NOTE).
    """
    _reseed()
    client = TestClient(app)
    suggestion = _recommend_lift(client, "plank", 0.6)

    assert suggestion["action"]["kind"] == "REDUCE"
    assert suggestion["decisive_voice"] == "SOFT_POLICY"

    cited = {c["factor"] for c in suggestion["explanation"]["contributions"]}
    assert "sleep_group" in cited and "f_core" in cited, (
        f"diffuse REDUCE must cite the recovery+fatigue MSS, got {cited}"
    )

    # Honest multi-factor phrase: a combination that *together* accounts for it (Bug-4 affirmative
    # phrasing) — no apologetic "no single factor decisive", no #10 belief leaks.
    text = suggestion["explanation"]["text"]
    assert text != "Adjustment applied with no additional cited factors."
    assert "combination of factors together account for it" in text
    assert "no single factor decisive" not in text
    # #10 belief-internal leak check. NB: "gain" is intentionally omitted here — the cited f_core
    # singleton phrase reads "...fatigue was 0.42 against threshold 0.85", and the naive substring
    # "gain" matches inside "a-gain-st". The meaningful belief-internal tokens are still asserted.
    for leak in ("variance", "run-length", "posterior", "covariance"):
        assert leak not in text.lower()


def test_dominant_squat_cites_minimal_set_only() -> None:
    """squat@1.0: fatigue_group dominates and alone reaches the coverage fraction.

    The MSS is then fatigue_group ALONE — the rule does not over-cite the (real but non-decisive)
    secondary atoms. Preserves the C-CITE single-group flagship behaviour.
    """
    _reseed()
    client = TestClient(app)
    suggestion = _recommend_lift(client, "squat", 1.0)

    assert suggestion["action"]["kind"] == "REDUCE"
    assert suggestion["decisive_voice"] == "SOFT_POLICY"

    contributions = suggestion["explanation"]["contributions"]
    cited = {c["factor"] for c in contributions}
    assert cited == {"fatigue_group"}, f"dominant REDUCE must cite fatigue_group alone, got {cited}"

    group = contributions[0]
    member_sum = sum(
        d["signed_magnitude"]
        for d in suggestion["explanation"]["discarded"]
        if d["factor"].startswith("f_")
    )
    assert abs(group["signed_magnitude"] - member_sum) < 1e-5
    assert "legs" in group["phrase"]

    text = suggestion["explanation"]["text"]
    # Single-driver phrasing (NOT the multi-factor "combination" phrase); members ranked by |fatigue|.
    assert text == "Adjustment selected because fatigue is elevated across glutes, legs and core."
    assert "combination" not in text


def test_genuinely_empty_plank_keeps_unchanged() -> None:
    """Low-demand plank: a near-zero / KEEP decision still renders the honest KEEP phrasing.

    Distinguishes the GENUINELY-empty case (no surviving drivers above the noise floor) from the
    diffuse-but-real case above — the MSS rule must NOT fabricate a citation here.
    """
    _reseed()
    client = TestClient(app)
    suggestion = _recommend_lift(client, "plank", 0.5)

    assert suggestion["action"]["kind"] == "KEEP"
    assert suggestion["explanation"]["contributions"] == []
    assert suggestion["explanation"]["text"] == (
        "Plan remains unchanged — demand fits current readiness."
    )
