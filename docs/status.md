# Project status

Snapshot: **2026-11-18**. This page summarizes available evidence; it is not a new acceptance gate.

The H2 F1 pilot's returned Kaggle M1 export has verified completed-job evidence. A separate
[saved-artifact review](circuit_validation_pilot_review.md) compares its forecasts with the saved Colab B1/B3
forecasts, preserving both platform identities. M1 has substantially worse absolute forecast
error; a favorable OOD/ID ratio does not establish useful accuracy. The separate baseline byte
audit now verifies B1's complete archive and all B3 model/checkpoint/core artifacts. B3's per-origin
cache collection remains on Drive, outside that independent core backup. Numerical resume replay
and production confidence intervals remain unestablished. H2/G2/P2 are still open.

The separate [M1 diagnostic design](checkpoint_diagnostics_v1.md) is declared before diagnostic execution.
It compares saved versus analytically profiled training offsets, audits archived loss scales and
checks a fixed replay selection. It uses frozen checkpoints with zero new neural fits or optimizer
updates. Its [runner and thin Kaggle notebook](checkpoint_diagnostics_run.md) now have a verified full
user-run diagnostic: ten checkpoint populations, 40 member replay controls and eight exact-mixture
ensemble controls. The [diagnostic review](checkpoint_diagnostics_review.md) preserves all members, residual
shape error and original results. Offset adjustment alone is insufficient; normalization causality
and a training remedy remain unestablished. No local model execution or new training was performed.

The [post-diagnostic decision review](post_diagnostic_decision_review.md) is complete locally.
It recommends preparing uncertainty analysis from the already saved F1 forecasts before new fits.
All six forecast files reproduce the prior matched point comparison; paired bootstrap remains
NOT RUN. The separate [saved-only declaration](forecast_uncertainty_v1.md), adapter and
[Kaggle CPU notebook](forecast_uncertainty_run.md) are now prepared with no-fit checks and verified
transport. Next is user-launched preflight, then continuation to the declared full resampling budget.
This does not change the original T13 matrix, select P2 or authorize new training.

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
   diagnostic and subsequent decision review are also complete. The saved-F1 uncertainty notebook
   is prepared; run and verify its remote CPU results before considering more fits. Full H2,
   production intervals and G2 remain open. The broader planning-only
   bundle and completed calibration notebook retain their respective preparation/execution lineage.
2. Resolve the remaining T13 comparisons, ablations, sensitivity work, within-known-circuit
   validation and the user's P2 decision. One completed mid-phi M2 sweep would not close all of G2.
3. Implement and verify the frozen predictor and pit-strategy simulator/benchmarks.
4. Resolve the holdout protocol, freeze the selected model and then perform the one-time temporal
   holdout evaluation. Existing development results do not stand in for this test.
5. Release reproducible source, selected data and model artifacts with cards, hashes and a tested
   download/load path. The intended GitHub/Hugging Face releases are not completed by local cleanup.

## How to describe the work

Supported scope today: a reproducible forecasting research pipeline using JAX, circuit-held-out
evaluation, checkpoint continuation and artifact provenance.

Claims that remain unsupported include production deployment, completed pit-stop optimization,
full end-to-end strategy validation and a general accuracy improvement over the strongest baseline.
After publication, add the actual release links and verified release scope before extending these claims.
