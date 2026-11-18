# Six-fold anchoring and calibration review

This report consolidates two completed, separately declared saved-model studies:

- Pilot: `apexpinn.quality_anchor/v1`, F2/F5.
- Extension: `apexpinn.quality_anchor_extension/v2`, F1/F3/F4/F6.

The combined view is **secondary descriptive evidence**. Each study keeps its original primary
population, method identity and saved bootstrap intervals. No combined interval or significance
claim is introduced. The v2 F4/C5 h3/h5 restoration exception remains documented in its own method.

## Run from existing results

Use completed result directories containing `declaration.json`, `completion.json`, the replay
audit, saved forecasts, evaluation and report receipts. The command reads those files and checks
their hash chain. It recalculates point metrics without loading models, fitting, inference,
bootstrap resampling or calibration. It needs no Colab runtime or new data retrieval.

```powershell
.venv/Scripts/python.exe scripts/review_anchor_studies.py `
  --pilot data/quality_anchor_imports/quality_anchor_v1_pilot_01_complete_20261113/payload/run `
  --extension data/quality_anchor_imports/quality_anchor_extension_v2_01_complete_20261114/payload/run `
  --out data/reviews/quality_anchor_sixfold_v1_20261115
```

Use a new output directory for each review version. The command refuses to overwrite an existing
review or write inside a source study. Original numerical and report files are never modified.
The current run produced `review.json`, `review.receipt.json`, `review.md` and `report.receipt.json`.
Local generated data remains excluded from publication until a separate release decision.

To repair a missing presentation from the saved numerical review:

```powershell
.venv/Scripts/python.exe scripts/review_anchor_studies.py `
  --out data/reviews/quality_anchor_sixfold_v1_20261115 --report-only
```

This checks the numerical receipt and renders the saved review only. It does not rescore sources.
An altered existing report is rejected; preserve it and create a new version for a revised builder.

## Read the results correctly

The combined pooled RMSE is the square root of total squared error divided by total origins.
It is not an average of fold RMSEs. The report also provides an equal-fold summary to expose
the weighting difference. All four arms and both M2/B0 models remain available in the JSON.

Coverage is reported at the original nominal 50% and 90% levels, alongside interval width, bias,
CRPS, event/stint counts and origin N. Coverage gaps are descriptive percentage-point differences,
not new pass/fail thresholds. All circuits and compounds remain visible, including small groups.
Two coverage levels are not a complete calibration curve.

High pooled coverage can hide undercoverage on one circuit and conservative intervals elsewhere.
An improved point forecast does not automatically repair uncertainty, because this experiment
deliberately retained the original predictive component scales. The report does not select or fit
a scale correction using outer-test residuals.

The loader verifies source completion and the numerical/report receipt chain. Full original
history/model replay checks were performed during the separate source imports. This consolidation
does not rerun those models or claim to repeat every original cache check.

## Next decision

Review conditional calibration before spending more GPU time. Any correction needs a separate
method declaration and training-circuit/inner calibration data. Inspect the availability and split
provenance of saved calibration models before promising an inference-only follow-up. Never use
these outer-test errors to fit a correction and call it untouched validation.

Follow-up, 2026-11-15: the [F3 declaration](anchor_calibration_f3_v1.md) records a feasible reuse
route through the separate clean-calibration ensemble. Artifact/split checks passed. It requires
new remote anchored inference and one calibration-only scale estimate, with zero neural fits.
Execution remains NOT RUN; the original six-fold ensembles do not establish this split separation.

The PRD G2 gate concerns completeness of M1/M2, ablations, phi-sweep and failure evidence; its
10% improvement research target is not a pass condition. This report does not close G2/P2,
implement H2, freeze a predictor or validate the simulator/temporal holdout. Those remain separate
tasks and user-owned decisions. No new fits, cloud uploads, commits or publication are authorized
by generating the review.
