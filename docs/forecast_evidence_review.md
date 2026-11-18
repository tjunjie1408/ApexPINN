# Consolidated forecasting evidence

The generated [report](../reports/forecast_evidence_v1.md) puts the completed six-fold anchoring
review beside the clean F3 interval-calibration study. It preserves their separate populations,
training conditions and method identities. It does not pool scores across these study families,
fit another model/calibrator, estimate new intervals or accept a scientific gate.

The source data and archives remain local. The report's source ledger and the saved JSON contain
their hashes and evidence scope. Local report creation is separate from a GitHub/Hugging Face release.

## Generate from verified saved results

```powershell
.venv/Scripts/python.exe scripts/report_forecast_evidence.py `
  --anchor data/reviews/quality_anchor_sixfold_v1_20261115 `
  --calibration data/anchor_calibration_imports/anchor_calibration_f3_v1_01_complete_20261115 `
  --out data/reviews/forecast_evidence_v1_20261115 `
  --report-path reports/forecast_evidence_v1.md
```

Use a new output folder/version for a changed source or analysis. The command refuses an existing
output directory, overlapping source/output paths or a changed existing Markdown target.
It writes `summary.json`, its SHA-256 receipt, `summary.md` and a report receipt. The optional
report path receives an identical local Markdown copy. No notebook or remote runtime is required.

The anchor reader checks its numerical/report receipt chain and original study scope. The
calibration reader checks the verified import and archive identity, completed evaluation/report
chain, reserved calibration roles and weights, fit accounting, paired point metrics and scale
identity. These checks reuse the earlier full history/replay/metric audits; they do not execute
the models, repeat those audits or re-estimate the calibration factor.

## Repair presentation from the saved consolidation

```powershell
.venv/Scripts/python.exe scripts/report_forecast_evidence.py `
  --out data/reviews/forecast_evidence_v1_20261115 --report-only `
  --report-path reports/forecast_evidence_v1.md
```

This mode needs the saved summary and receipt only. It checks that existing report content agrees
and restores missing Markdown without rereading the original studies. The source fingerprints
describe the earlier consolidation, not a fresh source audit during presentation repair.

## Read the conclusions within their scope

The anchor experiment compares point forecasts for M2 and B0 with shared histories. The clean F3
experiment compares intervals from the same saved clean ensemble before/after a reserved-F5 scale.
Its weights and training population differ from the original six-fold models. It does not provide
a calibrated B0 comparison or repair Monaco, which is outside the F3 comparison population.

Original pilot/extension bootstrap intervals are reproduced with their own study labels. Combined
six-fold point reductions remain descriptive. The F3 study has no newly estimated confidence
intervals. Conditional undercoverage, excessive coverage at another level and unavailable Montreal
targets remain visible. Checksums establish artifact identity rather than scientific correctness.

Remaining T13 evidence and user P2 review precede predictor freezing, simulation and temporal
holdout. The next priority decision is separate from report generation and requires no new GPU
run merely to inspect the evidence.
