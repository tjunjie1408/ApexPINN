# Quality and anchoring experiment proposal

Method ID: `apexpinn.quality_anchor/v1`. Prepared 2026-11-12.
Status: **IMPLEMENTATION PREPARED; REMOTE EXECUTION NOT RUN** (2026-11-13).
This is the first version of a separate
exploratory study, not a replacement for the original T13 method. The user has
authorized runner/notebook preparation, not execution or acceptance of new results.

## Question and competing explanations

Does the shared pace anchor amplify unusually slow historical laps or retain
outdated pace information, and can a past-only change improve forecasts with the
existing trained models?

**Observed evidence:** the saved six-fold review finds nearly equal primary-horizon
M2 and B0 RMSE. Its separate failure diagnostic identifies extreme errors with
large historical-mean gaps, but also late Monaco origins with small mean gaps and
large model adjustments. Sources are the local generated artifacts listed below.

**Hypothesis:** a robust residual location estimate, a shorter history, or their
combination reduces sensitivity to those historical observations.

**Alternative:** the slow observations contain valid pace information; a short
window increases noise or misses thermal evolution. Monaco's errors may originate
in the forecast shape or covariate shift. Improved anchoring elsewhere would not
establish a solution to Monaco or identify a unique physical cause.

This proposal tests inference-time anchoring only. It introduces no lap-quality
threshold, deletes no observations, and changes no training population. A later
data-cleaning or retraining experiment needs its own method declaration and
training-only rule selection.

## Fixed comparison

Use the original M2 and B0 models, with four arms for each:

| Arm | Historical residuals used | Location estimator | Purpose |
| :--- | :--- | :--- | :--- |
| `mean_all` | All originally scored past laps | Arithmetic mean | Original control |
| `median_all` | Same laps as the control | Median | Robustness to extreme residuals |
| `mean_last3` | Exact original laps t0-2, t0-1, t0 | Arithmetic mean | Sensitivity to older history |
| `median_last3` | Same three laps | Median | Combined intervention |

All choices in this section are **Assumed design choices**, not measured optimal
settings. The primary contrast is fixed as **M2 `median_last3` versus M2
`mean_all`**. Other arms explain which factor changes the result; they cannot
replace the primary contrast after outcomes are read. Report the corresponding
B0 contrasts to distinguish a shared-anchor effect from an M2-specific effect.

For member m, let f_m(tau) be its original, unanchored forecast shape and let
r_m(tau) = y(tau) - f_m(tau). For each arm A:

```text
b_m,A(t0) = location_A({r_m(tau): tau in history_A(t0)})
mu_m,A(t0+h) = f_m(t0+h) + b_m,A(t0)
```

For an even number of values, median means the average of the middle two sorted
values. History contains only `is_scored_lap == True` observations with
`stint_lap <= t0`, matching the original guard. The three recent laps must be
consecutive original laps, not three arbitrarily spaced clean observations.
Do not compute the median of lap times and then add the original mean residual
correction; the estimator acts on member residuals.

Keep original ODE parameters, model weights, five members, normalization, q history
and future-q scenario, corrected targets, traffic filter and origin eligibility.
Keep phi at the original static `mid` value, 0.06 s/lap. No hyperparameter search,
refit, optimizer update, new calibration factor or change to S1 is included.
The original minimum of three consecutive clean historical laps still applies.
These retained numerical settings come from the original methods and shared
contracts, not from selecting new results: `configs/t13_cloud_v1.yaml`,
`configs/decisions_v1.yaml`, `src/apexpinn/models/stints.py::anchor_offset`
and `src/apexpinn/data/guards.py::slice_at_origin`. The corrected target remains
`lap_time_s - phi * (race_length_laps - race_lap)` as in the original protocol.

## Bounded pilot population

Proposed scope: all original h5 endpoints in **F2 and F5**. These folds cover the
already diagnosed Monaco bias and the extreme slow-history example. They were
chosen after inspecting results, so the study is explicitly **post-hoc and
exploratory**.

**Inferred from saved observations:** expected counts are F2 = 1,990 and
F5 = 2,817, totaling 4,807 unique endpoints per arm and model. Source:
`data/reviews/m2_mid_sixfold_20261112_final_v1/review.json`, `metrics` rows with
`dimension=fold`, `model=M2`, `horizon=5`; total = 1,990 + 2,817.
These counts are not independent sample sizes.

Do not isolate only Monaco, trim extremes, intersect away missing rows, or replace
failed predictions. Every arm must have exactly the original keys and targets.
Report incomplete execution as incomplete. No temporal holdout is accessed.
An all-six expansion is outside this pilot and requires its scope to be fixed
before expansion results are produced. Neither pilot nor expansion becomes an
untouched confirmation test on these already inspected development folds.

## Replay before alternatives

1. Verify input archive receipts and payload hashes, Gold/normalization identity,
   original method and numerical source snapshots. Keep input files read-only.
2. Restore each original final M2 member, without fitting. Locate original B0
   coefficients. If coefficients must be reconstructed from frozen predictions,
   document the algebra and verify against other origins and horizons; no future
   observations may be used to recover them. Failure to restore either model
   blocks the paired experiment, rather than authorizing fresh fits.
3. Replay `mean_all` for every pilot endpoint. Require exact keys, targets and
   base-input provenance, and absolute differences no greater than **1e-8 s** for original
   member means, ensemble mean and ensemble sigma. This tolerance is a proposed
   numerical replay rule. Do not relax it after a mismatch; diagnose the mismatch
   before producing alternative-arm scores.
4. Evaluate historical and future shapes once per member/origin, then derive the
   four offsets from those cached shapes. Do not repeat ODE integration for each
   estimator. Cache identities include source, model, Gold, scenario and origin.

The historical `eval/offset_diagnostic.py` restoration helper explicitly accepts
M1. The separate `eval/quality_anchor_remote.py` adapter now prepares M2
deserialization, raw/calibrated state verification and independent B0 replay.
Local tests use mocked serialization and crafted arithmetic only. Real M2
restoration and control replay remain NOT RUN until the user launches Colab.

## Uncertainty and evaluation

Retain original predictive component scales and equal weights. These saved
scales include both observation noise and original offset-estimation uncertainty.
For control replay, recompute the original scale as
`sqrt(noise**2 + max(mean((residual - mean(residual))**2), noise**2)/n_history)`.
For alternative anchors, retain the original saved component scales exactly.
Recompute the exact
Gaussian-mixture moments from the new member means:

```text
ensemble_mean = mean(member_means)
ensemble_variance = mean(original_component_scales**2) + var(member_means, ddof=0)
```

Compute interval quantiles and CRPS from the actual mixture using the existing
shared metric implementation. Do not impose a maximum-member-noise floor or
substitute a moment-matched Gaussian for the mixture. Changed anchors can change
between-member variance. Retaining original noise is a controlled comparison,
not a new uncertainty-calibration guarantee.

Primary result: pooled h5 RMSE reduction
`1 - RMSE(M2 median_last3) / RMSE(M2 mean_all)` over the fixed pilot population.
Positive values favor the proposed arm. Use the existing paired race-then-stint
bootstrap, **2,000 draws, seed 0, 95% percentile interval**, as a retained analysis
convention from the original review. Reuse identical resampled keys across arms.
This interval is conditional on the existing trained models; it does not capture
training randomness, post-hoc fold selection or method-selection uncertainty.

Always report RMSE, MAE, signed bias, CRPS, 50%/90% coverage and interval width,
with event/stint/origin counts, pooled and by fold, circuit and compound. Keep
original eligibility failures visible. Show the worst errors and paired changes
without deleting them. Secondary estimator/window contrasts and all stratum
comparisons are exploratory, without a multiplicity-adjusted discovery claim.

If the primary reduction is nonpositive, the proposed combined anchor does not
improve this pilot's pooled RMSE. If its interval spans zero, evidence for an
improvement remains inconclusive. A positive interval alone is insufficient to
claim a generally better predictor: inspect adverse fold/circuit results, bias,
CRPS and width. Do not conceal harm behind pooled coverage. No automatic
deployment or scientific acceptance threshold is introduced here.

These models and their hyperparameters were originally selected under mean
anchoring. The experiment estimates the effect of changing inference with those
weights, not the best possible retrained system. B1-B3 original metrics provide
historical context only. A changed-anchor M2 versus unchanged-anchor B3 is not a
controlled physics-versus-nonphysics comparison.

## Execution and artifact contract

New fits: **0**. New optimizer updates: **0**. These are proposed scope limits,
not results. M2 historical shape evaluation still requires model inference and
ODE solves, so elapsed time and credit cost are **Unknown / NOT MEASURED**.
Do not infer a runtime from the number of arms or promise a short session.

Any execution is user-launched on remote Colab with the user's preferred L4,
Python 3.12 and verified float64. Local work is limited to authoring, artifact
checks and explicit no-fit/no-inference tests. No runtime is allocated by review.

The runner persists per-origin completion, source/model/input hashes,
original and new member forecasts, offsets, history keys, elapsed time and
errors. Resume only hash-compatible completed records; incomplete writes are not
completed origins. Reject nonfinite values and mismatches explicitly. Save
numerical evaluation before rendering so a plotting failure can be repaired
without repeating inference. A fresh output root is required, for example
`data/quality_anchor/quality_anchor_v1_pilot_01/`; no original path is overwritten.

Expected independent outputs: declaration plus SHA-256 receipt, verified input
manifest, replay audit, per-origin forecasts/anchor audit, progress and process
logs, numerical evaluation, generated report and output receipt. The final
receipt must bind the method, source, inputs and outputs. A partial run remains
partial even if its report renders successfully. Runtime logs record actual
inference and rendering time separately.

## Evidence and next step

Local source artifacts used for this proposal:

| Artifact | SHA-256 |
| :--- | :--- |
| `data/reviews/m2_mid_sixfold_20261112_final_v1/review.json` | `97b787b64dc8ade740bc1027f5b52ed7863a44d32d142e23e0c1357cc279fd3c` |
| `data/reviews/m2_mid_failure_review_20261112_final_v1/diagnostic.json` | `ca0dab28ca52dbb0ca69fab587d4ea3ffc3ae351cc3d9004bb7afcb84abc045e` |

These are private local evidence references, not files promised in a public
checkout. Execution also needs the original hash-verified models, forecast
archives, Gold and source identities from the review's input manifest.

The runner and thin Colab notebook are prepared. They bind the method and source
hashes before any new model execution. Real replay and
all alternative-arm evaluation remain **NOT RUN**. No GPU budget has been spent
on this proposal. G2, P2, H2, the original missing comparison matrix, predictor
freezing and simulator work remain open. C6 policy must be resolved before
temporal-holdout model use. Original scientific results remain unchanged.

## Prepared workflow

Entry point: `scripts/run_quality_anchor.py`. Notebook:
`notebooks/colab/quality_anchor_v1.ipynb`. Settings:
`configs/quality_anchor_v1.yaml`. No existing model/training implementation is
modified. Package-version equality with the original numerical environment,
hosted L4, Python 3.12 and float64 are required before model restoration.

Local archive preparation is permitted without inference:

```powershell
uv run python scripts/run_quality_anchor.py prepare --sources <sources_manifest.json> --review <review.json> --out data/cloud_handoffs/quality_anchor_v1_inputs.zip
```

The ZIP includes current project Python code, frozen lockfile, the notebook and
method, original F2/F5 model weights and fit/job provenance, Gold with archived
normalization, original forecasts/eligibility audit and the frozen B0 predictions.
It uses the original F1 parquet as the common input carrier, just as the original
`run_models.py` did, and reapplies each archived fold transform without refitting.
Preparation checks that the reconstructed evaluation-frame hashes equal those
in the saved F2/F5 forecasts. Loading the standalone F2/F5 parquet directly does
not establish that equality, even when its file checksum is valid.
It excludes optimizer checkpoints because no optimization is resumed. Those
checkpoints remain preserved in their original source archives. Private planning
documents and credentials are excluded. Packaging does not upload anything.

After placing the ZIP in Drive `apexpinn/inputs`, open the notebook on hosted
Colab, paste the ZIP receipt SHA-256 and keep its RUN_ID unchanged. Its first
inference segment defaults to **20 new paired origins** as an Assumed cooperative
pause budget. This limit never selects a scored subset: no alternative-arm
evaluation exists until all 4,807 original origins pass replay. Inspect measured
time and logs before extending the same run with a larger pause budget or `None`.
No hard runtime or credit cap is promised.

Resume skips hash-compatible committed origins. One uncommitted interrupted
origin may repeat. Use one writer per run folder. Drive contains the mutable
`run/progress.json`, atomic per-origin checkpoints, original-control replay audit,
B0 recovery provenance and separately timestamped process logs/return codes.
Successful subprocess exit with status PARTIAL is a paused checkpoint, not a
completed experiment. The inference clock records adapter wall time, including
lazy restoration and B0 recovery in the first origin, not exclusively ODE time.

After complete replay, numerical `evaluation.json` and its receipt precede report
rendering. The following only repairs presentation from saved numerical evidence:

```bash
python scripts/run_quality_anchor.py report --out /content/drive/MyDrive/apexpinn/quality_anchor_runs/quality_anchor_v1_pilot_01/run
```

`completion.json` marks COMPLETE_EXPLORATORY only after verified evaluation and
successful rendering. The notebook can export partial or complete checkpoints
and process logs to a new Drive ZIP plus SHA-256 receipt. The prepared notebook
has no executed outputs: hosted installation, real model restoration, empirical
replay, elapsed inference time and final scientific results are NOT RUN.
Completed numerical evaluation and report files are reused after checksum checks;
resuming does not repeat inference or bootstrap a completed evaluation. Modified
completed artifacts are rejected for inspection, not silently overwritten.
