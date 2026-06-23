"""Unit tests for the Adams–MacKay BOCPD detector — C-BOCPD (R8).

The detector maintains a posterior over **run length** ``r_t`` (steps since the last change point)
via the Adams & MacKay (2007) message-passing recursion with a constant hazard and a Normal-Normal
(unknown mean, known observation variance) observation model on a scalar residual / innovation
stream.  These tests pin the four acceptance properties at the algorithm level:

* the run-length posterior is a proper distribution (normalised) every step;
* a stationary stream does **not** over-trigger (bounded false positives on a no-change control);
* an injected mean shift is detected within a bounded delay;
* the injury/illness flag is *corroborating* evidence (it may speed detection) — never the sole
  trigger, which is data-driven.

Source: R. P. Adams & D. J. C. MacKay, "Bayesian Online Changepoint Detection", 2007
(arXiv:0710.3742).  §16.
"""

from __future__ import annotations

import importlib
import inspect
import random

import pytest

from sculpt_api.engine.bocpd import BOCPD


def _make(**overrides):
    params = dict(
        hazard=0.02,            # H = 1/λ_cp; expected regime length ≈ 50 steps
        obs_variance=0.04,      # σ² of the stream under a fixed regime
        prior_mean=0.0,
        prior_var=1.0,          # wide ⇒ first observation of a fresh run dominates
        threshold=0.3,          # θ_cp on the change-point probability P(r_t = 0)
        max_run_length=200,
    )
    params.update(overrides)
    return BOCPD(**params)


# ---------------------------------------------------------------------------
# Proper-distribution / bookkeeping invariants
# ---------------------------------------------------------------------------

def test_run_length_distribution_normalised_each_step():
    det = _make()
    rng = random.Random(0)
    for _ in range(50):
        det.update(rng.gauss(0.0, 0.2))
        dist = det.run_length_distribution()
        assert all(p >= 0.0 for p in dist)
        assert sum(dist) == pytest.approx(1.0, abs=1e-9)


def test_reset_returns_to_prior():
    det = _make()
    for _ in range(10):
        det.update(0.0)
    det.reset()
    assert det.run_length_distribution() == [1.0]
    assert det.most_probable_run_length() == 0


def test_run_length_grows_on_stationary_stream():
    det = _make()
    rng = random.Random(1)
    for _ in range(40):
        det.update(rng.gauss(0.0, 0.2))
    # Under a single regime the MAP run length should track the number of steps (grow, not reset).
    assert det.most_probable_run_length() >= 20


# ---------------------------------------------------------------------------
# Bounded false positives on a no-change control
# ---------------------------------------------------------------------------

def test_no_overtrigger_on_stationary_control():
    det = _make()
    rng = random.Random(7)
    detections = sum(1 for _ in range(300) if det.update(rng.gauss(0.5, 0.2)))
    # A well-tuned detector fires on a pure-noise control only rarely (≪ the hazard would allow).
    assert detections <= 6, f"too many false positives on control: {detections}/300"


# ---------------------------------------------------------------------------
# Detection within a bounded delay after an injected shift
# ---------------------------------------------------------------------------

def test_detects_injected_mean_shift_within_bounded_delay():
    det = _make()
    rng = random.Random(11)
    # Warm up on regime A (mean 0.0).
    for _ in range(60):
        det.update(rng.gauss(0.0, 0.2))
    # Inject a clear regime shift (mean 0.0 → 1.0, a 5σ move) and time the detection.
    delay = None
    for step in range(40):
        fired = det.update(rng.gauss(1.0, 0.2))
        if fired:
            delay = step
            break
    assert delay is not None, "change point never detected"
    assert delay <= 5, f"detection delay too large: {delay} steps"


def test_most_probable_run_length_collapses_after_change():
    det = _make()
    rng = random.Random(3)
    for _ in range(60):
        det.update(rng.gauss(0.0, 0.2))
    long_run = det.most_probable_run_length()
    for _ in range(8):
        det.update(rng.gauss(1.5, 0.2))
    assert det.most_probable_run_length() < long_run
    assert det.most_probable_run_length() <= 8


# ---------------------------------------------------------------------------
# Injury = corroborating evidence (speeds detection; never the sole trigger)
# ---------------------------------------------------------------------------

def test_corroborating_evidence_does_not_fabricate_a_change():
    """A corroborating flag on a stationary stream must not, by itself, force a detection storm."""
    det = _make()
    rng = random.Random(5)
    detections = sum(
        1 for _ in range(200) if det.update(rng.gauss(0.0, 0.2), corroborating=True)
    )
    # The flag raises the hazard but the data is stationary ⇒ still bounded (not the sole trigger).
    assert detections <= 20, f"corroboration alone fabricated changes: {detections}/200"


def test_corroborating_evidence_speeds_detection_of_a_real_change():
    def delay_with(corroborating: bool) -> int:
        det = _make()
        rng = random.Random(99)
        for _ in range(60):
            det.update(rng.gauss(0.0, 0.2))
        for step in range(40):
            if det.update(rng.gauss(0.6, 0.2), corroborating=corroborating):
                return step
        return 999
    # With the same data and seed, corroborating evidence detects no later than without it.
    assert delay_with(corroborating=True) <= delay_with(corroborating=False)


# ---------------------------------------------------------------------------
# Engineering guardrail — pure-Python (no numpy on the shipped engine path)
# ---------------------------------------------------------------------------

def test_bocpd_module_is_pure_python_source():
    src = inspect.getsource(importlib.import_module("sculpt_api.engine.bocpd"))
    assert "import numpy" not in src
    assert "import matplotlib" not in src
