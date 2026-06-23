"""Housekeeping (C11): the shipped product must stay pure-Python — no numpy/matplotlib.

numpy and matplotlib are EVAL-ONLY dependencies (pyproject ``[eval]`` extra). The deployed
product — the engine (``sculpt_api.engine.*``) and the API (``sculpt_api.api.app``) — must import
and run without them, so the comparison/plotting stack never ships.

These tests import the product path in a subprocess where numpy/matplotlib imports are *blocked*,
proving the product never imports them (independent of whether they happen to be installed in the
dev/eval environment). A plain in-process ``sys.modules`` check would pass spuriously if some other
test already imported numpy; the subprocess + import-blocker is the airtight version.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap


def _run_blocked(import_body: str) -> subprocess.CompletedProcess:
    """Run ``import_body`` in a fresh interpreter where numpy/matplotlib imports raise."""
    script = textwrap.dedent(
        """
        import sys, importlib.abc, importlib.machinery

        BANNED = ("numpy", "matplotlib")

        class _Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                top = name.split(".")[0]
                if top in BANNED:
                    raise ImportError(f"BLOCKED eval-only dependency: {name}")
                return None

        sys.meta_path.insert(0, _Blocker())

        %s

        # Sanity: confirm the heavy deps really are absent from the product import graph.
        leaked = [m for m in sys.modules if m.split(".")[0] in BANNED]
        assert not leaked, f"product path imported eval-only deps: {leaked}"
        print("OK")
        """
    ) % import_body
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )


def test_engine_imports_without_numpy_or_matplotlib():
    body = textwrap.dedent(
        """
        import sculpt_api.engine.pipeline
        import sculpt_api.engine.bodystate
        import sculpt_api.engine.decision
        import sculpt_api.engine.readiness
        import sculpt_api.engine.demand
        import sculpt_api.engine.attribution
        import sculpt_api.engine.fatigue_ekf
        import sculpt_api.engine.recovery_pool
        import sculpt_api.engine.bocpd
        import sculpt_api.engine.sleep_need
        import sculpt_api.engine.cycle_sensitivity
        import sculpt_api.engine.render
        """
    )
    proc = _run_blocked(body)
    assert proc.returncode == 0, f"engine failed to import without numpy/matplotlib:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_api_app_imports_without_numpy_or_matplotlib():
    body = "import sculpt_api.api.app"
    proc = _run_blocked(body)
    assert proc.returncode == 0, f"API app failed to import without numpy/matplotlib:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_running_a_recommendation_needs_no_numpy_or_matplotlib():
    """A full engine recommend() call must execute with numpy/matplotlib import blocked."""
    body = textwrap.dedent(
        """
        from sculpt_api.engine.pipeline import recommend
        from sculpt_api.kb import DEFAULT_KB
        from sculpt_api.kb.config import get_config

        result = recommend(
            user_state={"fatigue_baseline": {"legs": 0.3, "glutes": 0.2}},
            plan=[{"id": "i0", "exercise_id": "squat", "planned_intensity": 0.8, "planned_reps": 5}],
            session_progress={"completed": []},
            kb=DEFAULT_KB,
            config=get_config(),
            observations={"sleep_hours": 6.0, "sleep_need_hours": 7.5, "hrv": 50.0,
                          "hrv_baseline": 60.0, "menstrual_cycle_day": 20},
            user_id="u0",
            day=0,
        )
        assert result.suggestions, "engine produced no suggestion"
        """
    )
    proc = _run_blocked(body)
    assert proc.returncode == 0, f"engine recommend() needs numpy/matplotlib:\n{proc.stderr}"
    assert "OK" in proc.stdout
