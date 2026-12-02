# Saved F1 forecast uncertainty results

The separately declared F1 analysis completed on Kaggle CPU on 2026-11-18. The full worker
continued from the preflight's 100 draws and reached 2,000. All eight comparisons have 2,000
valid draws. The saved checkpoint chain, original point summary, numerical receipts and report
receipts passed local verification. The reported interval endpoints were independently calculated
from the saved draws. Sources are the [declaration](forecast_uncertainty_v1.md) and the local
`data/kaggle_imports/forecast_uncertainty_f1_20261118/import_verification.json`.

## Forecast error at the primary horizon

Observed from the sealed point summary at five laps, F1 and mid phi. Each model scored the
same 2,097 origins on known circuits with reserved stints (ID) and 2,292 on held-out circuits
(OOD). The model ensembles were trained on their original Kaggle or Colab runtimes.

| Model | ID RMSE (s) | OOD RMSE (s) | OOD / ID RMSE |
| :--- | ---: | ---: | ---: |
| M1 | 12.460 | 11.088 | 0.890 |
| B1 | 0.988 | 0.921 | 0.933 |
| B3 | 0.967 | 0.927 | 0.958 |

## Paired comparison intervals

Observed from the verified full evaluation and saved checkpoint draws. The contrast subtracts
each baseline's log OOD/ID RMSE ratio from M1's. Negative values favor M1 on that ratio.
Intervals use the declared event-then-stint bootstrap with weights shared across models and
roles. Each interval applies to its individual comparison and conditions on the saved
ensembles and F1 split.

| Horizon (laps) | M1 vs. B1 contrast | 95% interval | M1 vs. B3 contrast | 95% interval |
| ---: | ---: | :--- | ---: | :--- |
| 1 | −0.048 | [−0.744, +0.609] | −0.066 | [−0.777, +0.615] |
| 3 | −0.056 | [−0.711, +0.558] | −0.075 | [−0.769, +0.564] |
| **5** | **−0.047** | **[−0.698, +0.558]** | **−0.074** | **[−0.741, +0.552]** |
| 10 | −0.182 | [−0.919, +0.470] | −0.224 | [−0.981, +0.438] |

All eight intervals include zero. The F1 pilot leaves the direction of M1's relative
degradation advantage unresolved. M1 also has much larger absolute errors in both roles.
These results address one fold and one phi setting. Full H2 remains open, and the intervals
do not measure predictive coverage or uncertainty from retraining.

## Execution and recovery record

Observed from the summary and attempt logs. The preflight worker took 8.409 seconds and
committed 100 draws. The full worker took 14.015 seconds and committed 1,900 further draws.
These durations exclude notebook setup, report rendering and export. The full archive contains
the two original preflight checkpoints byte for byte and the complete chain of 40 checkpoints.
Both archived workers exited successfully. Local verification read saved artifacts and calculated
quantiles. Study resampling and model execution were NOT RUN locally.

| Export | SHA-256 |
| :--- | :--- |
| Preflight `54d133a04ee6` | `f856ba313667710f4a0ba7c0d0131e680bd45a116cff4586c065108639b0ba9b` |
| Full `c94a52b81db2` | `b387bedebcf4a9c83fac1dd70aa1753d2033e33e83452b5682834ab763d51c57` |

## Next T13 choice

The completed F1 bootstrap leaves the existing M1 comparison as adverse absolute-error
evidence. The frozen checkpoint diagnostic also found substantial residual training error
after profiling offsets. A new paired M1 intervention could test a specific mechanism, but
the current evidence identifies no intervention with a demonstrated benefit. Preserve the
M1 result as a comparator. See the [checkpoint diagnostic review](checkpoint_diagnostics_review.md).

The next engine-specific task is to reconcile saved or interrupted M2 low/high-phi jobs, then
select the first outstanding cell under the original T13 method. This tests sensitivity to
the race-lap correction for the current M2 engine. A fresh cell has 30 declared fit slots
(20 tuning, five inner scale and five final). The historical inventory lists 12 unaccounted
M2 low/high cells. That gives a conditional 360 slots across those cells if no compatible
attempts already exist. A first pass found no matching entries in the immediate local import
and handoff directories or the named T13 jobs and matching export names in the project Drive.
Differently named archives and Kaggle outputs outside those locations remain unchecked.
The scope and results are recorded in `next_task_inventory.json` beside the import verification.
The broader original matrix also includes M1 and its ablations. See the [T13 evidence inventory](forecast_evidence_priorities.md).

The first candidate for a one-cell start is **M2/F2/low/main**. F2 is the lowest-numbered fold
with a native completed mid-phi job in the reviewed Drive lineage. Starting with low phi follows
increasing phi order. The local F2 low-phi development parquet matches its frozen manifest, and
`scripts/run_models.py` accepts the required selectors. The older F4–F6 mid-phi notebook is
specific to that completed work. A low-phi handoff and any cloud execution are still pending.

The original six-fold M2/B1 five-lap paired RMSE reduction in that inventory is 5.42%, with
a 95% interval from −4.95% to +16.97%. That is a different population and statistic from the
F1 M1 ratio analysis. It leaves the direction of the pooled M2 accuracy effect uncertain.
No real-data profile, decisive physics loss, or hybrid closure result emerged from this
F1 analysis. P1 still specifies M2 as engine and M1 as comparator. P2 remains the user's
decision. T13, G2, predictor freezing and the simulator remain open.
