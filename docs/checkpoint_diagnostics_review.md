# Frozen H2 M1 diagnostic review

## Full diagnostic verified

Status: **VERIFIED_FULL_DIAGNOSTIC_COMPLETE**, 2026-11-17. The original declaration, r2 seal,
trained models, offsets, optimizer state and saved forecasts remain unchanged.

Observed source: local
`data/kaggle_imports/h2_m1_diag_full_20261117_8ee920dece78/import_verification.json`,
original `payload/diagnostic/evaluation.json`, its numerical receipt and saved unit arrays.
All ten checkpoints completed their original eligible training batches. Each of the five scale
members covers 1,002 stints and 16,295 observed laps; each of the five final members covers
1,158 stints and 19,516 observed laps. Stage populations overlap; these are five paired seeds,
not ten independent seeds. Do not pool stages into an independent sample.

Observed final-checkpoint training RMSE, with the same masks and frozen shapes. Offset percentages
are inferred as `100 * offset_share_of_training_sse` from the saved decomposition:

| Final member | Saved-offset RMSE (s) | Profiled-shape RMSE (s) | Offset share of training SSE (%) |
| :--- | ---: | ---: | ---: |
| 0 | 5.752934 | 3.959903 | 52.621 |
| 1 | 16.782427 | 12.724209 | 42.515 |
| 2 | 17.242435 | 11.078534 | 58.717 |
| 3 | 48.719277 | 32.224460 | 56.251 |
| 4 | 13.849286 | 10.164025 | 46.139 |

All 715 transport payloads, numerical/report receipts and execution bindings verify. All 346
shape batches and five eight-control bundles are present. Every observed target and mask matches
the original Gold metadata. All ten complete offset vectors hash-match their finished fits, and
training-noise/floor plus additive-MSE checks reconcile. The 50 selected original fit/model/state
files remain hash-identical. All 40 member controls and eight exact-mixture
ensemble controls match the original means/sigmas exactly, with maximum absolute differences of 0 s.
These checks validate the declared diagnostic and fixed replay scope, not every possible forecast.

Inferred: offset adjustment alone does not explain the error of these frozen checkpoints. Even
the optimal training offsets leave substantial residual shape error. This component may contain
observation noise, data anomalies, misspecification and optimization error; the decomposition cannot
identify which caused it. Initialization normalizer variability is descriptive evidence, not a
causal finding. Profiled training offsets are not an improved held-out predictor.

Observed worker timing: the full attempt completed in 49.238 seconds, excluding environment
setup/export. It began with one committed preflight shape batch and eight controls, then loaded ten
checkpoints, committed 345 further shape batches and four further eight-control bundles. No tuning,
new parameter gradients or optimizer updates ran. This was frozen forward evaluation, not training.

No further Kaggle execution is needed for this diagnostic. The subsequent
[local decision review](post_diagnostic_decision_review.md) recommends preparing uncertainty analysis
from existing F1 forecasts before more fitting. A causal M1 control and additional M2/T13 work remain
separate alternatives. No new training method, budget, P2 decision, G2 acceptance, predictor freeze
or simulator launch is established here.

Full archive: `h2_m1_diagnostic_v1_run01_8ee920dece78.zip`.
SHA-256: `dc72231d7f6fa185e96112036b43019056a6ae7ed4c14f8b8e3bcbdd87393ac9`.

## Earlier verified preflight

The earlier user-run preflight was verified before full execution. This is the
[separately declared method](checkpoint_diagnostics_v1.md), using its unchanged r2 execution seal.
No model was loaded or evaluated locally during import.

Observed source: local
`data/kaggle_imports/h2_m1_diag_preflight_20261117_15b13dc7e81f/import_verification.json`,
original `payload/diagnostic/preflight.json`, its numerical receipt and unit arrays.

| Quantity | Observed result | Population/instrument |
| :--- | :--- | :--- |
| Newly diagnosed checkpoint | Final member 0 | Original frozen H2 M1/F1/mid checkpoint |
| Training subset | 3 stints, 20 usable laps | The fixed hash-selected preflight stints; original masks |
| Saved-offset training RMSE | 2.008620 s | Masked training residuals on this subset |
| Profiled-shape training RMSE | 1.487754 s | Same frozen shape, training-only analytic offsets |
| Offset component | 1.821143 s²; 45.139% of training SSE | Exact additive decomposition on this subset |
| Replayed member/origin/horizon controls | 8 of 8 pass | Member 0, ID/OOD, horizons 1/3/5/10 |
| Maximum mean/sigma replay difference | 0 s / 0 s | Original pinned component forecast rows |

The subset contains both offset and residual curve-shape error. Profiling offsets changes this
training-only comparison; it does not replace saved forecasts or establish held-out improvement.
Do not extrapolate this offset share to all training stints, members or folds. The saved loss-scale
tables cover older trace records from ten fits; they are not ten newly completed decompositions.

All supplied ZIP/receipt/summary hashes, all 15 payload files, numerical/report receipts, execution
binding and the saved trace audit match their sources. Saved float64 arrays reproduce the subset
arithmetic, masks and counts. Original protected files remain unchanged.

Observed timing source: the two original process JSON/log pairs under `payload/logs/`.
The first preflight worker took 32.031 seconds and recorded model loading, one shape-batch commit
and eight controls. The later 17.015-second worker reused those units without loading a model.
Neither includes environment setup/export, and neither is a full-run duration estimate.

## Historical full-run instructions after preflight

The preflight gate is satisfied in this exported output. In the same compatible Kaggle session,
set `PHASE = 'full'` and `ALLOW_FULL = True`, rerun the settings cell, then rerun the run cell.
Keep the same `OUTPUT`. Full execution reuses the preflight units and automatically renders and
exports on success. Its declared process cap is 1,800 seconds, not a runtime promise.

If the session is gone, restore the exact preflight result ZIP and SHA through the
[existing guide](checkpoint_diagnostics_run.md) before selecting full. This preserves the completed units:

- Archive: `h2_m1_diagnostic_v1_run01_15b13dc7e81f.zip`
- SHA-256: `e2e7f11511db102bfb537f16890223613debc0a94b83e763a9b17530cac01716`

Those full-run instructions have now been completed and verified by the later export above.
Preserve the earlier preflight archive as lineage; do not rerun it or full as routine setup.
G2/P2, a causal training remedy and predictor freezing remain open.
