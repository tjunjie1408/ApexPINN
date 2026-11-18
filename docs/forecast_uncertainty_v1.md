# Saved F1 pilot uncertainty v1

Declared 2026-11-18, after reviewing the original point results and before computing these
uncertainty results. Method: `apexpinn.h2_f1_saved_uncertainty/v1` in
[`configs/h2_f1_uncertainty_v1.yaml`](../configs/h2_f1_uncertainty_v1.yaml).
This is post-result uncertainty analysis of a fixed pilot, not untouched confirmatory full H2.

## Fixed inputs and question

Use the original M1/B1/B3 F1/mid saved forecasts, jobs and reviewed source identities. Preserve
Kaggle M1 and Colab baseline identities separately; do not synthesize a common execution root.
The parent pilot review, checkpoint addendum, decision review, jobs and original bootstrap source
are pinned by SHA-256. No weights, Gold data, new predictions, fitting or predictive-noise changes
are required. The existing `h2_report.collect` guards remain unchanged and are not called here.

Observed cohort from the [decision review](post_diagnostic_decision_review.md): 55,419 saved
records, 18,473 per model across horizons 1/3/5/10. Each model has 8,670 ID and 9,803 OOD records
across those horizons. Exact origin/target/partition pairing and per-model ensemble lineage are
required; do not silently intersect different populations or remove adverse outcomes.

The statistic is `log(OOD_RMSE/ID_RMSE)_M1 - log(OOD_RMSE/ID_RMSE)_baseline`, for B1 and B3.
Horizon five is primary. All eight baseline/horizon contrasts are reported without selection.
Negative contrasts favor M1's relative ratio only. Always report absolute ID/OOD RMSE and counts;
M1's favorable point ratio coexists with poor absolute errors.

## Resampling and inference

Retain the existing pilot's 2,000 replicates, seed 0, global original-event then original-stint
hierarchy, and shared multiplicities across models/roles/fold copies. Reuse the unchanged
`cluster_weights` and preserve the existing `bootstrap_contrasts` random-draw order and arithmetic.
The incremental implementation must match the original on tiny crafted no-fit fixtures.
Use NumPy float64 and the original NumPy version 2.5.4 under Python 3.12.

Intervals use the 0.025/0.975 empirical quantiles, per comparison. They are not simultaneous
coverage across baselines/horizons. Results condition on the fixed trained ensembles and F1 split;
they exclude retraining uncertainty and do not establish all-fold H2, G2, P2 or predictive-band
calibration. This analysis cannot turn the existing adverse absolute errors into useful accuracy.

If a replicate has an empty role, nonpositive denominator or undefined ratio, retain null. Do not
redraw, discard, stratify after the fact or change the seed. Any undefined replicate makes that
comparison INCOMPLETE with no CI, exactly as the existing source specifies. Execution may complete
all 2,000 draws while interval status is INCOMPLETE_REPLICATES. This is a valid reported limitation,
not permission to tune away the problem. Revisions require a separate version and preserved outputs.

## Bounded execution and recovery

Declared operational choices (`Assumed`, not measured durations): preflight 100 replicates under
a 120-second worker cap, followed by the remaining replicates under a 600-second full-worker cap.
Environment setup, report rendering and export are outside those caps. The first 100 are part of
the same 2,000-draw stream; preflight publishes no CI. Full waits for a matching successful preflight
and an explicit user launch. No GPU is required; all production resampling remains user-launched
on hosted Kaggle CPU, with no local production resampling or fitting.

Checkpoint every 50 replicates with all samples/nulls, completed count, full NumPy PCG64 state,
source/input/method binding and an immutable prior-checkpoint chain. Publish the latest pointer
atomically. Resume compatible committed state only; never restart the RNG at seed 0 midstream.
Uncommitted interruption overhead is Unknown. Changed/corrupt state stops rather than reseeding.
The hosted controller exclusively locks its output and terminates/kills a child at its cap.

Persist timestamped progress and per-attempt stdout/stderr/status. A 30-second heartbeat indicates
controller liveness only; committed resample counts show work progress. Missing initial commit
pointers, corruption or identity drift preserve partial artifacts for explicit recovery.

Before publishing numerical completion, recheck inputs. Save the numerical result and its
checkpoint/point-metric receipt before rendering. Keep report-only and export-only paths with
no sampling. Package output and logs as a separate ZIP/receipt/summary; fresh-session restoration
requires the explicit result ZIP and SHA-256, compatible binding and a new output directory.
No local working directory alone establishes an external backup.

No training scope or original T13 requirement changes. G2 and P2 remain open; no predictor is
frozen, simulator started or temporal holdout read. Current preparation and no-fit QA are separate
from user execution and later independent import/verification of the real uncertainty results.
