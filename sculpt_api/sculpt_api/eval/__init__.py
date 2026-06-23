"""Eval harness — EVAL-ONLY package (Part I §10, Part II §3.5).

This package is **not part of the product path**. It lives under ``sculpt_api/eval/`` and is
used exclusively by the evaluation scripts and tests to benchmark the glass-box engine against
black-box baselines.

Contents
--------
* ``protocol``  — shared ``Recommender`` ABC that both the engine and baselines implement.
* ``simulator`` — KB-independent synthetic ground-truth generator (anti-circularity, §10).
* ``metrics``   — faithfulness, decision quality, data-efficiency metrics.
* ``baselines`` — black-box baseline ``Recommender`` implementations (linear learner +
                  post-hoc perturbation-SHAP).
* ``run_eval``  — top-level evaluation runner.

DESIGN_REFERENCE §10 / §3.5 compliance:
  - Simulator generative process is structurally unlike the engine: nonlinear factor interactions,
    a simple sine-based latent sleep-need process, within-session fatigue as a true driver,
    KB-independent magnitudes/durations/noise.  A linear sim that mirrors the engine is VOID.
  - The engine is always deterministic; stochastic baselines are seeded and averaged.
  - SHAP on baselines is perturbation-based post-hoc; the engine's Shapley is exact and intrinsic.
"""
