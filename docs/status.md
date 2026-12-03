# Project status

Snapshot: **2026-11-18** (governance and holdout addendum **2026-12-03**). This page summarizes available evidence; it is not a new acceptance gate.

The H2 F1 pilot's returned Kaggle M1 export has verified completed-job evidence. A separate
[saved-artifact review](circuit_validation_pilot_review.md) compares its forecasts with the saved Colab B1/B3
forecasts, preserving both platform identities. M1 has substantially worse absolute forecast
error; a favorable OOD/ID ratio does not establish useful accuracy. The separate baseline byte
audit now verifies B1's complete archive and all B3 model/checkpoint/core artifacts. B3's per-origin
cache collection remains on Drive, outside that independent core backup. Native baseline resume
replay remains unestablished. At the 2026-11-18 snapshot H2/G2/P2 were open; by 2026-12-03, user
pivot `P2` was decided as `R2` (`experiments/pivots.md`), the 2025 `C6` policy (`configs/holdout_2025_r2_policy_v1.yaml`), zero-fit 30-member `R2` (`T14`) bundle, `T18` evaluator, and missing-stint Silver guard fix were committed locally pre-holdout (`e00147b6`), `T16` CPU and WSL2 RTX 5060 GPU float64 simulator benchmarks completed (`reports/benchmark.md`; remote datacenter GPU rows `NOT RUN`), and the one-shot 2025 temporal holdout evaluation (`T18`) completed cleanly on all 24 configured events (`20` eligible dry races; `3` wet races plus `2025_miami` excluded for upstream missing FastF1 stint metadata; `reports/holdout_2025.md`, zero fitting).

The separate [M1 diagnostic design](checkpoint_diagnostics_v1.md) is declared before diagnostic execution.
It compares saved versus analytically profiled training offsets, audits archived loss scales and
checks a fixed replay selection. It uses frozen checkpoints with zero new neural fits or optimizer
updates. Its [runner and thin Kaggle notebook](checkpoint_diagnostics_run.md) now have a verified full
user-run diagnostic: ten checkpoint populations, 40 member replay controls and eight exact-mixture
ensemble controls. The [diagnostic review](checkpoint_diagnostics_review.md) preserves all members, residual
shape error and original results. Offset adjustment alone is insufficient; normalization causality
and a training remedy remain unestablished. No local model execution or new training was performed.

The [saved F1 uncertainty study](forecast_uncertainty_review.md) completed its full declared
bootstrap. All eight intervals include zero. The F1 evidence leaves the relative ratio advantage
unresolved, while M1's absolute forecast errors remain much larger than B1/B3's. The next T13
task is to reconcile existing M2 low/high-phi attempts before selecting an outstanding job.

## Established work

- The synthetic study is complete and frozen. The [S1 report](../reports/s1_identifiability.md)
  retains failed recovery and identifiability outcomes rather than changing thresholds after the fact.
- The accepted development data pipeline and real B0-B3 benchmark are documented in the
  [data report](../reports/data_report.md) and [baseline report](../reports/eval_baselines.md).
- Saved real-data M2/mid artifacts through F6 have been imported and reviewed locally, including
  the separate recovered F1 lineage. This is a selected part of T13, not its full matrix.
- The user-run F2/F5 anchor pilot and F1/F3/F4/F6 v2 extension are complete in their declared
  exploratory scopes. The [six-fold review](anchor_sixfold_review.md) preserves both method identities,
  original source intervals and the v2 F4/C5 restoration exception. Combined metrics are descriptive.
- The separate clean-calibration F3 pilot has a completed local artifact-verification record.
  Its [method declaration](calibration_clean_v1.md) remains the original pre-execution statement.
- The [consolidated evidence report](../reports/forecast_evidence_v1.md) now presents the anchoring
  and clean F3 calibration findings with separate source populations and original study intervals.
  Its [report command](forecast_evidence_review.md) uses saved results only.
- Remote execution has full-state checkpoints, trial accounting, timestamped logs and verified ZIP
  transport. A failed process, a recovered evaluation and a completed job retain distinct provenance.

The M2 completion records are local artifacts, not public download links:
`data/colab_imports/t13_m2_f{2,3,4,5}_mid_run01_completion_check.json` and
`data/colab_imports/calib_clean_m2_f3_mid_v1_completion_check.json`.
The complete six-fold M2 source review is
`data/reviews/m2_mid_sixfold_20261112_final_v1/review.json`; the new anchor consolidation is
`data/reviews/quality_anchor_sixfold_v1_20261115/review.json`.
Their eventual publication needs a separate artifact release with stable identifiers and hashes.

## Current analytical limitation

The earlier Kaggle setup blocker is historical; F6 completion and checkpoint handoffs were
subsequently imported. Current evidence shows that changing the residual anchor helps both
M2 and B0 point forecasts. This does not establish a physics-specific advantage or resolve
conditional calibration. High pooled interval coverage can coexist with circuit-level undercoverage.
Any calibration correction needs a separately declared method and training-only/inner calibration
evidence. Do not tune it on the current outer-test errors and call that untouched validation.

The [F3 anchor-calibration follow-up](anchor_calibration_f3_v1.md) is now declared separately.
Its clean-pilot weights reserve F5 for calibration and F3 for comparison. The [runner and thin notebook](anchor_calibration_f3_run.md)
were delivered and user-run execution is complete in the declared F3/h5 scope. All source controls,
calibration population/weight identities, fixed-factor transformations, saved metric rows and
completion/report receipts passed import checks. Previous checkpoints and interrupted-attempt
records were preserved. Observed source: local
`data/anchor_calibration_imports/anchor_calibration_f3_v1_01_complete_20261115/import_verification.json`.
The paired interval comparison improves pooled CRPS and reduces excess coverage without changing
point forecasts. Conditional calibration remains uneven. This result does not establish independent
clean calibration for all folds, repair Monaco or establish superiority over B0.

## Remaining work

1. The [T13 evidence review](forecast_evidence_priorities.md) and [H2 design proposal](circuit_validation_design_v1.md)
   are complete locally. The [role-aware runner](circuit_validation_run.md) is authored with no-fit checks;
   The user selected the [F1 pilot](circuit_validation_pilot_v1.md): M1/B1/B3, 80 slots, with stop/preserve for
   interrupted B1 fits. The pilot's M1, B1 and B3 execution evidence has now been imported and reviewed;
   the original prepared no-fit preflight remains historical lineage. The separate frozen M1
   diagnostic, subsequent decision review and saved F1 uncertainty analysis are complete.
   Full H2, including its cross-fold intervals, and G2 remain open. The broader planning-only
   bundle and completed calibration notebook retain their respective preparation/execution lineage.
2. Resolve the remaining T13 comparisons, ablations, sensitivity work, within-known-circuit
   validation and the user's P2 decision. One completed mid-phi M2 sweep would not close all of G2.
3. Optional remote Colab/datacenter L4/T4 timing rows for `T16` (`reports/benchmark.md`; local CPU and WSL2 RTX 5060 GPU float64 rows complete).
4. Completed 2025 `T18` one-shot evaluation review (`reports/holdout_2025.md`; `verification.json` flags all `true`), plus user decision on local commit/push of the post-holdout manuscript and `benchmark.md` updates.
5. Release reproducible source, selected data and model artifacts with cards, hashes and a tested
   download/load path. The intended GitHub/Hugging Face releases are not completed by local cleanup.

## How to describe the work

Supported scope today: a reproducible forecasting research pipeline using JAX, circuit-held-out
evaluation, checkpoint continuation and artifact provenance.

Claims that remain unsupported include production deployment, completed pit-stop optimization,
full end-to-end strategy validation and a general accuracy improvement over the strongest baseline.
After publication, add the actual release links and verified release scope before extending these claims.
