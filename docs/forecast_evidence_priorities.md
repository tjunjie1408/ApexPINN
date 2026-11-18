# T13 evidence and execution priorities

Current follow-up, 2026-11-18: the [post-diagnostic decision review](post_diagnostic_decision_review.md)
supersedes the next-action recommendation below. The F1 reserved-stint pilot and frozen M1 diagnostic
are now implemented, user-run and verified in their separate scopes. Pilot paired uncertainty remains
NOT RUN; its [separate CPU notebook](forecast_uncertainty_run.md) is now prepared before more fits. The inventory/table below
remains the historical 2026-11-15 snapshot, not a live cloud census; its original-T13 counts are not
filled by the later H2 pilot. No original matrix, scientific requirement or P2 decision is changed.

Review date: 2026-11-15. This is a local evidence audit and recommendation, not a new experiment
declaration, a GPU launch or a P2 decision. The user's existing P1 choice remains M2 as the
forecasting engine with M1 as comparator. G2 remains unestablished.

## What the saved artifacts establish

Observed source: local `data/reviews/t13_evidence_audit_20261115/inventory.json` and its SHA-256
receipt. Its source ledger binds the reviewed archives, completion checks, declarations, planning
requirements and collector/training code. No model was loaded or executed in this audit.

The collector in `src/apexpinn/eval/physics_report.py` expects the following scientific job cells.
A cell is one model/fold/phi/variant configuration, containing several member fits.

| Family | Required cells | Accounted cells | Not found in reviewed records |
| :--- | ---: | ---: | ---: |
| M1 main, all folds and phi settings | 18 | 1 | 17 |
| M2 main, all folds and phi settings | 18 | 6 | 12 |
| Four M1 ablations, all folds and phi settings | 72 | 0 | 72 |
| Total | 108 | 7 | 101 |

Counts are Observed from the collector grid and archived metadata, not a percentage of project
completion. Absence from this inventory does not prove that no other cloud output or partial
checkpoint exists. These cells use status `NOT_FOUND_IN_REVIEWED_RECORDS`. Import or reconcile
compatible existing work before launching anything new.

The accounted configurations are M1/F1/mid/main and M2/F1 through F6/mid/main. Their lineage differs:

- Six native completed job records are available. M2/F1 instead has verified recovered forecast
  evaluation and physics evidence; its original missing `job.json` and failed process remain recorded.
- M2/F6 uses the separately declared Kaggle method. Its numerical settings match the Colab method;
  method ID, declaration status and execution location differ. Its raw decisions-file hash differs
  only because of line endings, with equal parsed content. Keep both original identities.
- The historical F6 Downloads path is unavailable. The protected project ZIP matches the recorded
  archive SHA-256. This audit records the live mirror without editing the old source manifest.

## Completeness and scientific conclusions are separate

| Evidence area | Current scope | Remaining requirement or limitation |
| :--- | :--- | :--- |
| Real B0-B3 baseline evaluation | Accepted G1, outside the physics-job grid | Retain matched populations and source identities in comparisons |
| M2 primary-phi forecasts | All six folds, original four horizons | Low/high phi cells remain unaccounted locally |
| M1 comparison | F1/mid only | Other main cells and their dependent ablations remain unaccounted |
| S3 strata and S4 physics diagnostics | Present for the accounted configurations | Does not provide diagnostics for missing cells; retain adverse results |
| H2 known-circuit validation | Runner explicitly lists it as unimplemented | Needs independently reserved validation stints, not training residuals or an inner held-out circuit |
| Restart evidence | Archived M1/M2 restart oracle reports PASS | Reuse its recorded scope; restart success does not establish scientific quality |
| Canonical full physics report | `reports/eval_physics.md` absent in this checkout | Per-run reports exist; creating a filename alone cannot establish G2 |
| P2 | Not evaluated formally | User decision after reviewing applicable evidence and remaining gaps |

Sources: inventory fields `M1_restart_oracle`, `M2_physics_by_fold`, `H2`,
`canonical_eval_physics_report_present`; the collector's required-grid and `not_established` fields;
local PLAN T13, PRD H1-H3/S2/G2, and `experiments/pivots.md`. These local planning documents remain
excluded from publication. H2 is a separate hypothesis experiment, not another row in the job grid.
G2 is a completeness gate; the research accuracy target is not its pass threshold.

Observed M1/F1 h5 RMSE is 11.216809 s over 2,292 predictions, from its native completion review.
The saved offset diagnostic reduces full-training-stint residual error but leaves shape error.
Those offsets use all training-stint labels and cannot be treated as prospective predictions.
Finite losses and a completed step budget do not establish convergence or a specific failure cause.
Repeating that completed diagnostic is not the next priority.

Observed original six-fold M2 versus B1 paired h5 RMSE reduction is 5.419%, with the saved 95%
interval [-4.951%, 16.971%]. Source: `M2_original_paired_h5`, copied from the original six-fold
review without resampling. This does not establish a physics advantage or a physics loss beyond
the interval. The later anchor and clean-calibration studies have separate methods/populations;
their improvements cannot replace the original M1 hypothesis or fill missing T13 cells.

## Conditional cost, without a GPU-hour claim

Observed execution accounting in `src/apexpinn/train/physics_study.py` gives each main job
20 tuning fits, five fixed-configuration inner scale fits and five final fits. Each M1 ablation
reuses its matching main hyperparameters and needs five inner scale fits plus five final fits,
without a new tuning search. These inner scale fits train neural models; they differ from the
recent single-scalar calibration recipe.

| Unaccounted family | Cells | Fits per fresh cell | Conditional fit slots |
| :--- | ---: | ---: | ---: |
| M1 main | 17 | 30 | 510 |
| M2 main | 12 | 30 | 360 |
| M1 ablations | 72 | 10 | 720 |
| Total | 101 | Varies | 1,590 |

Inferred formula: `17*30 + 12*30 + 72*10 = 1590`. This assumes none of the unaccounted cells has
already consumed completed, failed or partial budget slots elsewhere. It excludes evaluation,
diagnostics and H2 work, so it is neither a runtime estimate nor a billing forecast. Do not multiply
recent inference-only timing by this fit count. Current cloud credits and future GPU hours are Unknown.

## Recommended order before more compute

1. **Prepare the H2 split and execution design first.** Specify independent validation stints within
   known training circuits, training-only normalization/tuning roles, matched ID/OOD comparisons and
   model identities. Existing final models already used their training stints, so their training
   errors cannot become independent ID validation through postprocessing. A separately versioned
   declaration must precede any new H2 fits. This review does not choose split fractions or fit models.
2. **Resolve scope and budget with the user.** Keeping the original matrix preserves the declared
   comparisons and negative evidence, but its conditional fit count is substantial. A separately
   declared, bounded M2-focused study is an alternative for limited credits; it cannot silently drop
   original M1 requirements, change frozen budgets or close the original G2. P1 need not be reopened.
3. **Reconcile cloud checkpoints, then schedule only the selected work.** Under unchanged T13 scope,
   the twelve M2 low/high main cells directly test engine sensitivity. Their conditional 360 fit
   slots do not cover the remaining M1 comparisons or H2. Declare any needed H2 reservations before
   new fitting, then review one bounded job's actual timing before a bulk launch.
4. **Respect dependencies.** Each M1 ablation follows the matching model/fold/phi main selection.
   The declared four M1 loss/input ablations cannot become M2 structural ablations by renaming them.
   A new M2 structural experiment needs its own declaration and outputs.
5. **Collect the selected evidence and review P2 explicitly.** Preserve failures, S3/S4 denominators,
   platform declarations, recovered records and original intervals. Predictor freezing, simulation
   and the temporal holdout remain downstream; do not use them to bypass the current evidence gap.

The strongest case for completing the full matrix is fidelity to the original comparative study.
The strongest reason to stage it is the cost and the risk of training more models before reserving
H2 data. Neither limited negative M1 results nor improved exploratory calibration proves that a
reduced study is equivalent to the original scope.

## P2 review boundaries

No new rung is selected here. The real-data flat-profile evidence needed for R1 is not established
by low residuals, weak forecasts or broad intervals. A single poor M1 fold does not by itself prove
the full real-data multi-seed stall trigger for R2, although the user's earlier P1/R2 choice remains
in force. The current M2/B1 interval spans zero, so it does not establish R3's physics-underperformance
trigger. R4 closure evidence and the constant-q ablation are not supplied by the anchor/calibration
follow-ups. Keep the pivot criteria and the user's decision distinct from this audit recommendation.

The audit is complete in its local artifact/metadata scope. Training, inference, new calibration,
bootstrap resampling, cloud allocation, upload, commit and publication were NOT RUN in this step.
Checksums establish artifact identity; detailed numerical audits are reused from the earlier imports.

Preparation follow-up: the [H2 validation proposal](circuit_validation_design_v1.md) now specifies the
reserved-stint design, data-only feasibility preview and execution dependencies. It remains unsealed
and unimplemented; the proposal does not establish the H2 result or authorize its fit budget.
