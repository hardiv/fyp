"""Provisional constants for the walking skeleton, tagged with OPEN(...) names."""

from __future__ import annotations

from typing import Any, Dict


def get_config() -> Dict[str, Any]:
    """Return deterministic configuration constants for the engine."""
    return {
        # OPEN(R_weights)
        "r_b0": 1.8,
        "r_b_sleep": 0.9,
        "r_b_hrv": 1.4,
        # ---------------------------------------------------------------
        # C10 — extended R(t) channels (Part II §1.5; R5 sign constraints, A.6 degradation).
        # Each channel is a non-negative *deviation* subtracted from b0; its weight is
        # sign-clamped against the MONOTONIC_CATALOGUE (a backwards/negative weight on a
        # decl-(-1) channel is projected to 0).  Channels with missing inputs drop out (A.6).
        # ---------------------------------------------------------------
        # OPEN(r_b_rhr) — resting-HR elevation penalty (rhr_elevation→systemic_recovery, -1).
        "r_b_rhr": 0.8,
        # OPEN(r_b_strain) — prior-day strain penalty (strain→systemic_recovery, -1).
        "r_b_strain": 0.6,
        # OPEN(r_b_illness) — illness/body-temp deviation penalty (illness→systemic_recovery, -1).
        "r_b_illness": 0.4,
        # OPEN(strain_baseline) / OPEN(strain_scale) — normalise wearable strain to a deviation.
        "strain_baseline": 12.0,
        "strain_scale": 10.0,
        # OPEN(illness_temp_scale) — normalise body-temperature deviation (°C) to [0, ~1].
        "illness_temp_scale": 1.0,
        # OPEN(global_readiness_defer_floor) — deliberate SAFETY threshold adjustment (NOT a
        # data-driven recalibration). HISTORY: C-CAL drove this to a degenerate 0.0 (base simulator
        # oracle never DEFERs); C-DEFER added genuinely defer-worthy scenarios and chose 0.05; C-READY
        # fixed the missing-muscle readiness bug and moved it to 0.08. RATIONALE for 0.20: a demanded
        # muscle at ≤20% readiness (≈80%+ fatigue) is genuinely not ready for a full session — at the
        # old 0.08 floor a leg day with legs/glutes readiness ~0.10 proceeded with only a REDUCE
        # instead of resting. Erring toward rest is the stated safety principle (the DEFER
        # precision↓/recall↑ trade, §6). CAVEAT: the eval DEFER numbers logged in CHECKPOINT_LOG.md
        # (precision 0.92 / recall 0.81) were measured at floor=0.08 and will shift with floor=0.20;
        # this threshold move is intentional, so the conductor re-runs eval if needed (NOT recalibrated
        # here — that would be circular for a stated-safety adjustment).
        "global_readiness_defer_floor": 0.20,
        # OPEN(readiness_scale) — multiplicative knob on the readiness scale shared by the
        # KEEP/REDUCE/DEFER thresholds (and by the attribution utility, so explanations stay faithful
        # to the decision). By design this knob moves the operating point WITHOUT changing which
        # factors are cited — so the calibration search now carries a faithfulness no-regress guard
        # (computed on the calibration split): it will not move the scale if doing so regresses
        # calibration-split Spearman. Post-C-READY that guard keeps the scale at the incumbent 0.75
        # (scale 1.0 cut calibration regret by only ~0.003 but regressed Spearman 0.20→0.17 and was
        # WORSE on held-out eval regret). Fit on the calibration split, not the eval set.
        "readiness_scale": 0.75,
        # OPEN(citation_coverage) τ_cov — minimal-sufficient-set (MSS) coverage fraction (C-MSS).
        # Citation is no longer a per-atom dominance bar (which left genuinely-diffuse decisions with
        # NOTHING cited); instead the smallest prefix of group atoms — ranked by |combined Shapley| —
        # whose cumulative |Shapley| reaches τ_cov of the surviving mass is cited (DeYoung et al.
        # ERASER sufficiency, DESIGN_REFERENCE §16: the minimal set that accounts for the decision).
        # 0.55 sits in the band that separates the seeded flagship cases: the dominant REDUCE
        # (fatigue ≈0.61 of mass) cites the single sufficient driver, while the diffuse REDUCE (two
        # equal ≈0.50 drivers) cites both. Selection-only over already-computed φ — never alters φ.
        "citation_coverage": 0.55,
        # OPEN(citation_noise_floor) ε — absolute |combined Shapley| below which a group atom is
        # dropped as noise before the MSS coverage walk, so a near-zero decision does not cite
        # microscopic contributions; if NO atom survives ε the decision is genuinely empty (cite
        # nothing / honest KEEP). 0.01 drops the tertiary autonomic singletons (strain/rhr/illness,
        # each <0.007 on the seeded persona) while retaining the real fatigue/sleep drivers (§16).
        "citation_noise_floor": 0.01,
        # OPEN(contribution_weights) provisional normaliser for within-session accumulator
        "fatigue_volume_scale": 4000.0,
        # OPEN(guardrail_catalogue)
        "fatigue_very_high": 0.85,
        "high_intensity_threshold": 0.80,
        # OPEN(action_magnitudes) — signed fractional intensity deltas applied to demand. Negative =
        # down-regulate (REDUCE); positive = progress / "go harder" (INCREASE, the §0/§6 intensity-up
        # action). Progression is conservative by design (you can always progress again next session).
        "action_values": {
            "KEEP": 0.0,
            "REDUCE.SLIGHT": -0.10,
            "REDUCE.MODERATE": -0.20,
            "REDUCE.SIGNIFICANT": -0.35,
            "INCREASE.SLIGHT": 0.05,
            "INCREASE.MODERATE": 0.10,
        },
        # OPEN(enable_progression) — master switch for the INCREASE ("go harder") action (design §0/§6
        # action space). DEFAULT False: the bare engine runs the protective-only policy (KEEP/REDUCE/
        # DEFER), which is what the KB-independent eval benchmark scores (its oracle does not model
        # progressive overload, so progression is out of that benchmark's scope). The PRODUCT API
        # (api/app.py) opts IN, so a real user under genuine headroom is told to progress.
        "enable_progression": False,
        # OPEN(progress_safety_margin) — progress (INCREASE) only if, AFTER the bump, EVERY demanded
        # muscle still sits within its readiness with this fractional buffer left, i.e.
        # demand·(1+inc) ≤ readiness·(1−margin). This single rule both gates progression (a workout
        # already near its readiness ceiling stays KEEP) and caps it (we never push intensity up to
        # the readiness limit — a margin is always retained). 0.05 ⇒ the smallest +5% bump needs
        # ≈10.5% headroom, a +10% bump ≈15.8% — so SLIGHT covers moderate headroom and MODERATE only
        # genuinely roomy sessions. Scale-invariant (ratio-based), so it generalises across users.
        "progress_safety_margin": 0.05,
        # OPEN(sleep_need_prior)
        "sleep_need_default_hours": 7.5,
        # OPEN(sleep_kalman: K, q_ℓ, q_s, σ_r², β₁ prior) — Part II §1.5 / Appendix A.1.
        # State-space sleep-need estimator: latent z = [level, a_1, b_1, ..., a_K, b_K].
        "sleep_kalman_harmonics": 2,            # K — Fourier harmonics on cycle_fraction (period 1.0)
        "sleep_kalman_q_level": 2.5e-3,         # q_ℓ — random-walk process noise on the level (hours²/day)
        "sleep_kalman_q_seasonal": 1.0e-5,      # q_s — tiny: seasonal shape ~static once learned
        "sleep_kalman_sigma_r2": 2.5e-3,        # σ_r² — measurement (recovery) noise variance
        "sleep_kalman_beta1": 0.25,             # β₁ — population-anchored recovery-per-hour-surplus slope
        "sleep_kalman_r_target": 0.85,          # r* — recovery level that defines "need met"
        "sleep_kalman_p0_level": 1.0,           # prior variance on the level (hours²)
        "sleep_kalman_p0_seasonal": 0.25,       # prior variance on each seasonal coefficient
        "sleep_kalman_anomaly_inflation": 50.0, # multiplier on q_ℓ when an anomaly/injury is flagged (A.1)
        # OPEN(sleep_need_bounds) — safe clamp on the reported estimate (latent stays unclamped)
        "sleep_need_min_hours": 4.0,
        "sleep_need_max_hours": 11.0,
        # OPEN(cycle_period) — default menstrual cycle length for phase normalisation (§1.6)
        "cycle_period_days_default": 28,

        # ---------------------------------------------------------------
        # OPEN(cycle_sens) — learned cycle sensitivity β_phase (DESIGN_REFERENCE §7 flagship; R5).
        # Scalar per-user Kalman/RLS estimator of how much the luteal phase worsens the sleep-deficit
        # recovery cost: m_phase(c) = 1 + β_phase·luteal(c).  WEAK prior (large P0) so the personal
        # posterior dominates the contested population value (#7); sign-constrained β_phase ≥ 0 (R5).
        # ---------------------------------------------------------------
        "cycle_sens_prior_mean": 0.15,   # weak population prior (matches the catalogue modulation amp)
        "cycle_sens_p0": 0.5,            # large prior variance → weak prior, posterior moves fast (#7)
        "cycle_sens_q": 1.0e-4,          # process noise: slow drift in sensitivity
        "cycle_sens_sigma_r2": 2.0e-3,   # recovery measurement noise variance
        "cycle_sens_r0": 0.86,           # population zero-deficit recovery (≈ σ(r_b0)); pinned known
        "cycle_sens_k_sleep": 0.18,      # recovery lost per hour of follicular sleep deficit; pinned
        "cycle_sens_min": 0.0,           # sign constraint: luteal cannot improve recovery (R5)
        "cycle_sens_max": 1.0,           # clamp on the reported sensitivity

        # ---------------------------------------------------------------
        # C3 — R10 Filtered-Fatigue EKF + ACWR (Part II §1.1–§1.2, R1/R10)
        # ---------------------------------------------------------------
        # OPEN(fatigue_decay_rate_default) ρ_default — per-muscle decay rate (days⁻¹).
        # Half-life ≈ ln2/ρ days; 0.35 ≈ ~2-day half-life (large-mover compound class, §1.4).
        "fatigue_decay_rate_default": 0.35,

        # OPEN(fatigue_process_noise) q_f — predict-step variance inflation on f_m.
        "fatigue_process_noise": 1e-3,

        # OPEN(fatigue_p0) — initial posterior variance (cold-start per muscle).
        "fatigue_p0": 0.05,

        # OPEN(acwr_lambda) λ_acwr — ACWR accumulation modulator strength (§1.2).
        # ψ(ω) = 1 + λ·max(0, 0.8 − ω); 0.5 means up to 50% amplification at ω=0.
        "acwr_lambda": 0.5,

        # OPEN(perf_obs_noise_work) σ_work² — work-residual channel noise (objective, tight).
        "perf_obs_noise_work": 0.05,

        # OPEN(perf_obs_noise_rpe) σ_rpe² — RPE-residual channel noise (subjective, wide).
        "perf_obs_noise_rpe": 0.15,

        # OPEN(perf_link_alpha_work) — |H| for work channel (H = −alpha, negative sign).
        "perf_link_alpha_work": 1.0,

        # OPEN(perf_link_rpe_scale) / OPEN(perf_link_rpe_offset) — linear RPE forward model.
        # ŷ_rpe = rpe_scale · f_m + rpe_offset  (monotone, OPEN; scale > 0 enforces sign).
        "perf_link_rpe_scale": 5.0,
        "perf_link_rpe_offset": 2.0,

        # ---------------------------------------------------------------
        # C-POOL — R2 hierarchical recovery-rate pooling (Part I §15 R2, Part II §1.4, #7).
        # log ρ_m^u = γ_u + c_{class(m)} + δ_m^u, fit online from R10 rest-gap innovations by a
        # partial-pooling Gaussian update (engine/recovery_pool.py). The muscle→class partition is
        # editable KB data in kb/muscle_classes.py (OPEN(muscle_class_partition)).
        # ---------------------------------------------------------------
        # OPEN(σ_γ, σ_class, σ_δ) — prior VARIANCES in log-rate space (Part II §1.4: σ_δ ≪ σ_γ so the
        # global factor γ_u moves first and the per-muscle deviation δ_m^u last). These set the
        # *initial* per-observation gain ordering K_γ > K_class > K_δ (derived, not asserted).
        "recovery_pool_sigma_gamma2": 0.25,   # σ_γ²  — personal global recovery factor (largest)
        "recovery_pool_sigma_class2": 0.06,   # σ_class² — shared muscle-class offset (intermediate)
        "recovery_pool_sigma_delta2": 0.01,   # σ_δ²  — per-muscle deviation (tight ⇒ heavily shrunk)
        # OPEN(restgap_to_rho_gain) — observation noise on a single rest-gap log-rate estimate.
        # Rest-gap innovations are noisy (a corrected-fatigue ratio over a few days), so this is wide;
        # it is the denominator term in every Kalman gain (larger ⇒ slower, more pooled).
        "recovery_pool_obs_noise2": 0.20,     # σ_obs²
        # OPEN(recovery_pool_floor_*) — variance FLOORS (the forgetting mechanism). Ordering is
        # INVERTED vs the priors on purpose: γ_u is a stable trait (small floor ⇒ it settles), while
        # the per-muscle δ_m^u is where slow drift / minor regime change lives (larger floor). This
        # keeps gains alive for tracking AND prevents γ_u from permanently absorbing per-muscle
        # residuals — so per-muscle rates converge to truth (no asymptotic shrinkage bias). The
        # principled forgetting trigger (regime change) is upgraded to BOCPD in R8 (C-BOCPD).
        "recovery_pool_floor_gamma": 1e-4,
        "recovery_pool_floor_class": 3e-4,
        "recovery_pool_floor_delta": 2e-3,
        # OPEN(recovery_pool_injury_inflation) — one-shot variance inflation when an injury is flagged,
        # for fast re-convergence of the affected rate. This is the R2 "injury inflation" seam that
        # R8 BOCPD (C-BOCPD) replaces with principled change-point evidence; the injury flag then
        # becomes corroborating evidence, not the sole trigger.
        "recovery_pool_injury_inflation": 25.0,
        # OPEN(recovery_pool_mu_class) — population mean log-rate per class μ_class. Empty ⇒ every
        # class defaults to log(fatigue_decay_rate_default): we do NOT seed per-class structure (the
        # partition is OPEN); class offsets are LEARNED from data, which also keeps the no-pooling
        # baseline comparison honest (any data-efficiency win comes from sharing, not a lucky prior).
        "recovery_pool_mu_class": {},

        # ---------------------------------------------------------------
        # C-BOCPD — R8 Bayesian Online Changepoint Detection (Part I §15 R8, Part II §1.4/§1.5, #12).
        # Adams & MacKay (2007, arXiv:0710.3742) run-length posterior on the rest-gap log-rate
        # innovation stream (engine/bocpd.py). Principled replacement for the ad-hoc inflation seam:
        # when a regime change is probable it drives the pooler/EKF covariance reset; the injury flag
        # becomes corroborating evidence (a local hazard boost), not the sole trigger.
        # ---------------------------------------------------------------
        # OPEN(recovery_pool_use_bocpd) — master switch: when True the pooler runs a per-(user,muscle)
        # BOCPD on the log-rate stream and inflates variances on a detected change (data-driven); when
        # False it falls back to the legacy one-shot injury inflation (the seam BOCPD upgrades). The
        # SHIPPED product runs BOCPD; isolation unit/demo configs that omit the key default to False so
        # the pure partial-pooling estimator (and the verified C-POOL numbers) are unchanged.
        "recovery_pool_use_bocpd": True,
        # OPEN(cp_hazard_rate) — constant hazard H = 1/λ_cp; expected regime length ≈ 50 rest-gap
        # observations. Larger ⇒ more eager to suspect a change (shorter assumed regimes).
        "cp_hazard_rate": 0.02,
        # OPEN(cp_obs_variance) — σ² of the log-rate stream WITHIN a regime (matches the rest-gap
        # observation noise recovery_pool_obs_noise2 in scale). The BOCPD observation model is
        # Normal-Normal (unknown run mean, this known variance).
        "cp_obs_variance": 0.20,
        # OPEN(cp_prior_var) — prior variance of a fresh run's level (wide ⇒ the first observation of a
        # new regime dominates, so a fresh run locks onto the new level fast). prior_mean defaults to
        # log(fatigue_decay_rate_default) (set in BOCPD.from_config).
        "cp_prior_var": 1.0,
        # OPEN(cp_detection_threshold) θ_cp — declare a change when P(r_t ≤ cp_run_horizon) exceeds
        # this. Higher ⇒ fewer false positives, slightly longer detection delay. 0.30 gives a bounded
        # control false-positive rate with a 1–2 step detection delay on a clear shift (see C-BOCPD log).
        "cp_detection_threshold": 0.30,
        # OPEN(cp_run_horizon) — the change-point statistic is the posterior mass on run lengths
        # 0..cp_run_horizon (a change has happened within the last few steps). Small (2) ⇒ specific.
        "cp_run_horizon": 2,
        # OPEN(cp_max_run_length) — truncation bound on the run-length vector (keeps per-step cost
        # constant; the dropped long-run tail carries negligible mass at this hazard).
        "cp_max_run_length": 200,
        # OPEN(cp_injury_hazard_boost) — the injury/illness flag is CORROBORATING evidence: for a
        # flagged step the hazard is multiplied by this (×4), speeding detection of a genuine shift
        # without, on a stationary stream, manufacturing one (the predictive likelihood still governs).
        "cp_injury_hazard_boost": 4.0,
        # OPEN(cp_ekf_reset_var) — on a detected change, the per-muscle fatigue EKF covariance Σ is
        # reset UP to (at least) this variance (≈ the cold-start fatigue_p0) so the correct step
        # re-converges fast — the principled replacement for the flat q_f inflation as the regime-change
        # mechanism (q_f stays as the gradual-drift floor).
        "cp_ekf_reset_var": 0.05,
    }
