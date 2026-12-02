# Documentation

## Getting started

| Guide | Purpose |
| :--- | :--- |
| [Project status](status.md) | Completed evidence, current blockers and unfinished research stages |
| [Reproduction](reproduction.md) | Environment, safe local checks, remote execution and result import |
| [Publication](publication.md) | Separate the GitHub source release from future dataset/model releases |
| [Notebook index](../notebooks/README.md) | Select an execution notebook without confusing historical runs |
| [MLflow tracking](tracking.md) | Import verified anchoring results and compare error and coverage by model and anchoring rule |

## Compare saved forecasts

| Guide | Purpose |
| :--- | :--- |
| [F1 saved-result review](circuit_validation_pilot_review.md) | Completed descriptive pilot comparison with separate platform identities, adverse M1 accuracy and explicit artifact-integrity limits |
| [M1 diagnostic review](checkpoint_diagnostics_review.md) | Verified full training decomposition and 40 exact member replay controls; residual shape error and causal limits retained |
| [Post-diagnostic decision review](post_diagnostic_decision_review.md) | Cost/dependency comparison after M1 diagnosis; prioritize saved F1 uncertainty before more fits, without changing P1/P2 or original scope |
| [Saved F1 uncertainty declaration](forecast_uncertainty_v1.md) | Separate fixed-forecast comparison, preserved bootstrap recipe and explicit incomplete-interval policy; no model work |
| [Saved F1 uncertainty notebook guide](forecast_uncertainty_run.md) | Completed Kaggle CPU execution and recovery workflow |
| [Saved F1 uncertainty results](forecast_uncertainty_review.md) | Verified resampling continuation, comparison intervals and remaining T13 decision |
| [Six-fold anchor review](anchor_sixfold_review.md) | Completed pilot/extension consolidation and conditional-calibration review from saved results |
| [Consolidated forecasting evidence](forecast_evidence_review.md) | Reproducible local report that keeps six-fold anchoring and clean F3 calibration separate |
| [Forecast evidence and priorities](forecast_evidence_priorities.md) | Accounted configurations, remaining comparisons, conditional fit budget and H2/P2 execution dependencies |

## Circuit validation and checkpoint diagnostics

| Guide | Purpose |
| :--- | :--- |
| [M1/F1 on Kaggle](circuit_pinn_kaggle_run.md) | Completed user-run M1 execution lineage, checkpoint exports and bootstrap transport corrections |
| [M1 frozen-checkpoint diagnostic](checkpoint_diagnostics_v1.md) | Original pre-execution offset/shape, saved loss and bounded replay declaration; zero new training |
| [M1 diagnostic execution](checkpoint_diagnostics_run.md) | Completed frozen-checkpoint diagnostic lineage; preserve the notebook rather than repeating completed work |
| [validation design proposal](circuit_validation_design_v1.md) | Whole-stint ID reservation, matched ID/OOD model identities, feasibility preview and proposed execution scope; not sealed or run |
| [runner and notebook guide](circuit_validation_run.md) | Authored runner, planning-only Colab notebook/input handoff, no-fit checks and explicit B1 interruption limitation; unsealed and not remotely run |
| [Declared H2 F1 pilot](circuit_validation_pilot_v1.md) | User-selected M1/B1/B3, 80 slots, explicit B1 interruption policy and sealed one-job notebook; default no-fit preflight, not executed |

## Anchoring and calibration methods

| Guide | Purpose |
| :--- | :--- |
| [Clean calibration v1](calibration_clean_v1.md) | Original declaration of the separate calibration experiment |
| [Quality and anchoring pilot](quality_anchor_v1.md) | Original pilot method; completed F2/F5 evidence retained |
| [Quality-anchor four-fold extension](quality_anchor_extension_v1.md) | Sealed F1/F3/F4/F6 method declaration |
| [Extension execution guide](quality_anchor_extension_run.md) | Prepared runner/notebook; blocked on missing F4/C5 h10 source evidence; NOT RUN |
| [Extension v2 exception](quality_anchor_extension_v2.md) | User-approved F4/C5 h3/h5 restoration exception; v1 preserved |
| [Extension v2 execution guide](quality_anchor_extension_v2_run.md) | Execution lineage for the completed four-fold comparison |
| [F3 anchor-calibration follow-up](anchor_calibration_f3_v1.md) | Original method declaration for the now-completed clean F3/h5 follow-up |
| [F3 calibration execution guide](anchor_calibration_f3_run.md) | Completed run's preflight, Drive logs, resume and report-repair lineage |

Scientific results are generated under `reports/`; edit their builders rather than the rendered reports.
Source files, saved run evidence, an executed cloud job and a published release are separate states.
Local planning documents are intentionally excluded from the public source tree.
