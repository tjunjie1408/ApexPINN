# Notebook index

Notebooks are thin execution wrappers. The user launches remote fitting; the package and CLI own
the model implementation. Local checks must not execute fitting cells.

## Prepared analyses

| Route | Entry point | Status |
| :--- | :--- | :--- |
| Saved F1 comparison uncertainty | [CPU notebook](kaggle/forecast_uncertainty_v1.ipynb), [guide](../docs/forecast_uncertainty_run.md) | Prepared, NOT RUN; resample frozen forecasts only, zero model fits/predictions; 100-draw preflight then continue to 2,000 |
| Circuit-validation preview | [Planning notebook](colab/circuit_validation_v1.ipynb), [guide](../docs/circuit_validation_run.md) | Prepared locally, unsealed and not executed; default plan skips environment installation/GPU checks, and H2 training stays disabled |
| Quality/anchoring extension | [F1/F3/F4/F6 notebook](colab/quality_anchor_extension_v1.ipynb), [execution guide](../docs/quality_anchor_extension_run.md) | Prepared, NOT RUN; source-evidence gate blocks missing F4/C5 h10 validation |

## Review saved results locally

| Route | Entry point | Status |
| :--- | :--- | :--- |
| Saved-results review | [Six-fold review command](../docs/anchor_sixfold_review.md) | Completed consolidation; reads saved results without Colab or model execution |
| Circuit pilot review | [Review command](../docs/circuit_validation_pilot_review.md) | Completed descriptive M1/B1/B3 forecast comparison; G2/P2 and full H2 remain open |
| Evidence consolidation | [Report and command](../docs/forecast_evidence_review.md) | Completed local comparison of separate anchor/calibration evidence; no notebook or GPU needed |

## Historical execution and recovery

| Route | Entry point | Status |
| :--- | :--- | :--- |
| Frozen PINN checkpoint diagnostic | [Diagnostic notebook](kaggle/checkpoint_diagnostics_v1.ipynb), [guide](../docs/checkpoint_diagnostics_run.md) | Full diagnostic verified; frozen-checkpoint evaluation complete, retain execution lineage |
| Circuit validation M1/F1 on Kaggle | [M1 notebook](kaggle/circuit_pinn_v1.ipynb), [guide](../docs/circuit_pinn_kaggle_run.md) | User-run M1 completed and saved forecasts reviewed; retain notebook/input lineage rather than rerunning completed work |
| Circuit validation F1 pilot | [Pilot notebook](colab/circuit_validation_pilot_v1.ipynb), [declared guide](../docs/circuit_validation_pilot_v1.md) | B1/B3 saved models audited; M1 completed through its separate Kaggle route. Preserve this notebook as execution lineage rather than repeating the pilot |
| F3 anchor calibration | [Saved-model notebook](colab/anchor_calibration_f3_v1.ipynb), [guide](../docs/anchor_calibration_f3_run.md) | Completed F3/h5 replay/calibration verified; retain launch/checkpoint lineage rather than rerunning as setup |
| Quality/anchoring pilot | [F2/F5 notebook](colab/quality_anchor_v1.ipynb), [method](../docs/quality_anchor_v1.md) | Completed exploratory evidence imported; preserve original launch artifacts |
| Quality/anchoring extension v2 | [Four-fold notebook](colab/quality_anchor_extension_v2.ipynb), [execution guide](../docs/quality_anchor_extension_v2_run.md) | Completed exploratory comparison imported; preserve the F4/C5 exception and do not rerun as routine setup |
| Kaggle | [F6 notebook](kaggle/train_m2_f6.ipynb), [instructions](kaggle/README.md) | Original F6 completed and included in the saved six-fold review; retained for handoff lineage, not a new pending run |
| Colab | [Remaining mid-fold notebook](colab/train_m2_remaining_mid.ipynb), [instructions](colab/README.md) | Existing L4/Drive workflow; select one fold explicitly and preserve its run identity |
| Calibration | [Clean F3 pilot](colab/calibration_clean_v1.ipynb) | Separate declared pilot; completed local evidence exists, so do not rerun it as routine setup |
| Diagnostics | [M1 offset diagnosis](colab/diagnose_m1_offsets.ipynb) | Saved-model investigation, separate from a new scientific tuning budget |

The fixed F2/F3 notebooks and original `train_folds*.ipynb` files are retained for their recorded
handoff/recovery lineage. They are not additional pending runs or permission to repeat completed folds.
Remote runs consume quotas even when the browser timer is stale. Inspect timestamped process logs
and fit progress, rather than allocating another session to refresh a display.

The separate GitHub/Hugging Face publication workflow is described in [publication](../docs/publication.md).
