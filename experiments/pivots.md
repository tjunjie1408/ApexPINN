# Pivot log

Rule (PRD section 8): every pivot is logged here with the triggering evidence, the date, and the rung. Checkpoints are evaluated with recorded evidence. Each rung keeps JAX, the physics-informed model, F1 data, and the simulator.

This file is written by hand. `scripts/run_s1.py` never writes it.

## P1 (status: decided, R2)

Checkpoint after milestone A1 (PLAN T5). The decision is the user's.

**Evidence**

- Report: [reports/s1_identifiability.md](../reports/s1_identifiability.md), sections "S1b recovery", "S1c identifiability", "S1d misspecification", and "P1 trigger evidence" (built from all 85 S1 study records: 40 main + 45 misspecification).
- Exploratory `M1` diagnostics report: [reports/s1_m1_diag.md](../reports/s1_m1_diag.md) (built from all 7 diagnostic variants in [experiments/s1_m1_diag/](s1_m1_diag/)).
- Run records: [experiments/s1/](s1/) (one JSON record per run, with config hash and run metadata) and [RECORD.md](../RECORD.md) sections 7, 7a, 8, and 9.

**Triggers (PRD section 8)**

| Rung | Model inside the simulator | Physics | Enter when | Observed evidence | Fires? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| R0 (plan) | `M1` PINN | Thermal + wear (`PROJECT §4.4`) | Default | `M1` recovers 0 of 10 main fits in `S1b` (`k_c` collapses -89.2% to -99.5% on all 30 compound estimates; residual ratios 3.270 to 227.347), fails `S1a` even with true states observed (`test_s1a_recovers_k_and_rho_with_states_observed`, `@pytest.mark.xfail(strict=True)`), and recovers 0 of 6 gated parameters across all 5 network-with-physics diagnostic variants in `reports/s1_m1_diag.md`. | Replaced by R2 |
| R1 | `M1` PINN | Wear-only latent state. Warm-up becomes an exponential `γ_c · e^(−τ/τ_w)` term with one global `τ_w` fitted on training folds. | **P1**: `S1c` marks `k_c` or `h_opt,c` non-identifiable at realistic noise; or **P2**: `k_c` profile likelihood on real data is flat (limit L1). | `reports/s1_identifiability.md`: mechanical R1 check is `trigger_condition_not_met`. Across all 10 main profiles (`v2 refined`), 0 of 13 parameters are `non-identifiable` at either 0.05 s or 0.15 s (0 `flat` profiles out of 130; 123 of 130 intervals cover the truth, 94.6%); at 0.15 s all three `h_opt_c` are `identifiable` (`sharp` on all 5 seeds) and all three `k_c` are `weakly_identifiable`; E5 is `not_refuted` (smallest relative Gauss-Newton eigenvalues `7.73e-4` to `0.002` at 0.05 s). | No |
| R2 | `M2` ODE as forecasting engine, `M1` reported as comparator | Same as current rung (`PROJECT §4.4`) | **P1/P2**: `M1` fails to converge across seeds (loss-term ratio stalls over 3 seeds after the tuning budget is spent), *after* trying the remedies in risk `R4`. | All `R4` remedies (init loss normalization, gradient-norm logging, hard ICs, curriculum warm-up and ramp, float64) and 5 exploratory `M1` variants (`budget_20k`, `physics_x10`, `bounded_h`, `colloc_128`, `width_128`) leave `M1` at 0 of 6 recovered (`k_c` -87.3% to -99.3%, with `width_128` triggering the mechanical stall flag), while closed-form least squares on the true ODE states (`true_state_ls`) recovers 6 of 6 (`0.0%` error, ratio `1.000`). On the same data, `M2` v1 recovers 5 of 10 fits in 15.6 s median and `M2v2` (3 prior starts) recovers 8 of 10 fits (48 of 48 gated parameters on seeds 1 to 4) in 54.3 s median. | **Yes (selected)** |

**Mechanical R2 reading**: the report's R2 indicator reads "loss-term ratio stalls" as declared in PLAN T5 (method declarations, "R2 indicator for P1"): an `M1` fit stalls when its objective fell by less than 1% over the last 20% of logged steps while its residual ratio stayed at or above 1.2. On the 10 v1 `M1` fits that mechanical indicator reads `indicator_absent` because the physics and regularization terms were still shifting (`-16.6%` to `-75.0%` over the last 20%) while the fits remained far above the noise floor (residual ratios `3.270` to `227.347`); on the `width_128` diagnostic variant the mechanical stall indicator fires (`+2.28%` over the last 20% at residual ratio `14.202`). Recovery failures and the `R4` remedies / diagnostic variants are evaluated here by user judgment.

**Context note**: `reports/data_probe.md` (warm-up visibility table, 10 development races) found a median all-stint gain of 0.000 s of the fastest scored lap over the first scored lap on 5 of the 10 races (2023_barcelona, 2024_bahrain, 2024_suzuka, 2024_spielberg, 2023_monza); the first scored lap is usually stint lap 2 because the out-lap is excluded (limit L1). Status `Inferred`: this informs how plausible R1 is on real data at checkpoint P2, whereas P1 is decided on the S1 evidence above.

**Decision** (check one)

- [ ] R0: stay on the plan.
- [ ] R1: wear-only latent state with an exponential warm-up term.
- [x] R2: `M2` as the forecasting engine, `M1` as comparator.

**Rationale**: `S1c` proves the thermal + wear ODE (`PROJECT §4.4`) is identifiable from lap times (`0` non-identifiable parameters at both `0.05` s and `0.15` s, `E5 not_refuted`, `R1 trigger_condition_not_met`, and `M2v2` recovers 8 of 10 fits and 48 of 48 gated parameters across seeds 1 to 4), so simplifying the physics (`R1`) is unwarranted at P1. Conversely, `M1` (soft-constraint PINN collocation) fails on 10 of 10 main fits in `S1b`, fails `S1a` even when true states `(h, w)` are observed, and fails on all 5 network-with-physics diagnostic variants (`budget_20k`, `physics_x10`, `bounded_h`, `colloc_128`, `width_128`), while direct least squares on the true states (`true_state_ls`) recovers all 6 gated parameters to `0.0%` error. Entering **R2** keeps the full thermal + wear ODE physics, promotes `M2` (differentiable Diffrax ODE model) to the primary forecasting engine for the simulator, and retains `M1` as a comparator (`--part misspec` and real-data folds still evaluate `M1` as comparator).

**Date**: 2026-11-01

**Reviewed by**: User (confirmed in session)

## P2 (status: decided, R2)

Checkpoint after milestone A4 and Stage 2 pooled LOCO evaluation (PLAN T13 / Branch 2 Route A `F1..F6`). The decision is the user's.

**Evidence**

- Historical `M2/mid` and `B0` checkpoints and zero-fit Route A calibration: [data/reviews/t13_consolidation_20261122/review.json](../data/reviews/t13_consolidation_20261122/review.json) and [data/reviews/simulator_route_a_v2_20261123/route_a_eval.json](../data/reviews/simulator_route_a_v2_20261123/route_a_eval.json).
- Branch 2 Route A Stage 1 (`loco/F4/mid`) and Stage 1B (`h2_2023_to_2024/mid`) gate reviews: [data/reviews/route_a_stage1_f4_review_20261125/review.json](../data/reviews/route_a_stage1_f4_review_20261125/review.json) and [data/reviews/route_a_stage1b_h2_review_20261127/review.json](../data/reviews/route_a_stage1b_h2_review_20261127/review.json).
- Stage 2 pooled 6-fold (`F1..F6`) zero-fit audit and third-perspective `gpt-6.2-sol` review: [data/reviews/route_a_stage2_pooled_6fold_20261202/review.json](../data/reviews/route_a_stage2_pooled_6fold_20261202/review.json), [data/reviews/route_a_stage2_pooled_6fold_20261202/report.md](../data/reviews/route_a_stage2_pooled_6fold_20261202/report.md), [data/reviews/route_a_stage2_pooled_6fold_20261202/third_perspective_review_gpt62sol.md](../data/reviews/route_a_stage2_pooled_6fold_20261202/third_perspective_review_gpt62sol.md), and [RECORD.md](../RECORD.md) sections 3, 11, and 12.

**Options evaluated**

| Candidate / Option | Model & Calibration Rule | Observed Development Evidence | Decision |
| :--- | :--- | :--- | :--- |
| **R2 (Option A, Selected)** | Retain frozen `M2_v1` plus zero-fit Route A empirical compound offsets and deterministic PAVA monotone projection (with causal known-circuit severity policy separately governed before freeze) | `route_a_eval.json` / pooled `N=29` primary dry races (`M2 emp.+PAVA` mean-ranked): mean first-stop gap `10.00` laps, median `9.00` laps, stop-count match `62.1%`, `HARD` usage `86.2%` (`93.1%` `p90`), zero `F5`/`F6` member physics collapse; Stage 1B causal `2023 -> 2024` `h=5` RMSE improves `0.758 -> 0.741 s` (`+2.24%`, 95% CI `[-6.56%, +8.59%]`) and actual 2-stop agreement rises `40.0% -> 60.0%` (`7.40` vs `11.00` mean laps) | **Yes (selected)** |
| **Branch 2 `v1` `all_dev` `T14` (Option B)** | Execute frozen `configs/m2_route_a_v1.yaml` `all_dev` refit (`18` fits, `inner_validation_fold: F6`, min inner `h=5` RMSE across 8 LRs ending at `0.1` with no pre-selection physics gate) | Pooled 6-fold Stage 2 stands at `HOLD_FOR_USER_REVIEW`: `h=5` RMSE `0.938897 s` (`+1.58% [-2.61%, +5.99%]` vs `M2_v1`), `100.0%` raw `HARD`, `H4` boot `tau 0.9208` (`min 0.8408` vs `0.8993`, `min 0.6224`); however `F5` (validated on `F6`, same inner fold as `all_dev`) and `F6` (validated on `F1`) both selected trial 7 (`lr=0.1`) with `3/5` collapsed members (`6/30` overall), bound saturation, negative adjacent `rho` margins (`-0.000061` / `-0.000077`), and primary `S5b` trailing uncalibrated `M2_v1` (`10.66` vs `8.55` mean laps, `10.00` vs `9.00` med, `58.6%` vs `62.1%` match) | Archived (`PREPARED_NOT_RUN`, `RUN_TRAINING = False`) |
| **Branch 2 `v2` (Option C)** | Declare a new development-only method requiring physical non-collapse eligibility before validation RMSE selection and multi-fold stability checks | Preserves `v1` records without new tuning compute yet adds a new development optimization branch prior to freeze | No (not selected) |

**Decision** (check one)

- [x] R2 (Option A): retain frozen `M2_v1` + zero-fit Route A empirical offsets and PAVA; keep Branch 2 `all_dev` (`T14`) disabled (`PREPARED_NOT_RUN`, `RUN_TRAINING = False`) and archived as development evidence.
- [ ] Option B: run unchanged frozen-config Branch 2 `all_dev` (`T14`) on Kaggle.
- [ ] Option C: declare a separately versioned physics-gated Branch 2 `v2`.

**Rationale**: Pooled 6-fold Stage 2 LOCO (`F1..F6`, `HOLD_FOR_USER_REVIEW`) and the `gpt-6.2-sol` third-perspective review (`BLOCKER` on unconstrained `all_dev` `v1` selection) confirm that raw Branch 2 passes `h=5` point parity (`0.9389 s`, `+1.58%` vs `M2_v1`) and eliminates `HARD` collapse (`100.0%`), but fails Group A physics in `F5` and `F6` (`lr=0.1`, `6/10` collapsed) and trails uncalibrated `M2_v1` on primary `S5b` alignment (`10.66` vs `8.55` mean laps, `58.6%` vs `62.1%` stop match). Under Option A (`R2`), the simulator keeps frozen `M2_v1` paired with zero-fit empirical compound offsets and PAVA (`10.00` mean / `9.00` median laps, `62.1%` match, `86.2%` `HARD`, no `F5`/`F6` collapse), while archiving Branch 2 Stage 1, Stage 1B, and pooled Stage 2 (`F1..F6`) as complete development evidence (`all_dev` `T14` remains `PREPARED_NOT_RUN`). The 2025 temporal holdout (`T18`) remains sealed until 2025 `C6` eligibility mapping, zero-fit `R2` `FrozenPredictor` packaging (`T14`), and explicit user authorization.

**Date**: 2026-12-02

**Reviewed by**: User (confirmed in session, "Option A")
