# Saved-model anchor calibration: F3 v1

Declared **2026-11-15**, method `apexpinn.anchor_calibration_f3/v1`.
The machine-readable specification is [the YAML declaration](../configs/anchor_calibration_f3_v1.yaml).
Status: **DECLARED, NOT RUN**. A runner, input bundle and notebook are not yet prepared.

## Question and scope

Does a single interval-scale correction, estimated on reserved development circuits, improve the
uncertainty of the fixed `median_last3` predictor without changing its point forecast?
This is a limited follow-up to the [six-fold anchor review](anchor_sixfold_review.md), not another
training sweep. Selection of this question and anchor follows inspection of development results.
The original F3 outer-test outcomes and clean-calibration pilot were already reviewed. Consequently
this is an exploratory development comparison, not a newly untouched confirmatory test.

Reuse the five completed models from `apexpinn.calibration_clean/v1`, F3/mid. Do not use the original
T13 F3 final models, another fold's weights, or the previous fitted scale factors as substitutes.
The new model-fit budget is **zero**; one scalar is estimated remotely from calibration residuals.
Thus this is saved-model inference plus calibration, not a claim that nothing is fitted at all.
The original clean pilot and all original six-fold results remain unchanged.

## Why this split can support the experiment

Observed source: `data/colab_imports/calib_clean_m2_f3_mid_v1_checkpoint_01/declaration.json`,
`identity.plan`; the original [clean-calibration declaration](calibration_clean_v1.md) explains why.

| Role | Circuit groups | Use in this follow-up |
| :--- | :--- | :--- |
| Original tuning training | F1, F2, F6 | Reuse the selected configuration; no search |
| Original tuning validation | F4 | Already incorporated into the final training population |
| Original final training | F1, F2, F4, F6 | Reuse weights, training-residual noise and numerical normalization |
| Reserved calibration | F5: Baku, Singapore, Austin, Mexico City | Estimate the single h5 scale |
| Outer comparison | F3: Barcelona, Montreal, Spielberg, Silverstone | Evaluate the frozen scale |

F5 and F3 were excluded from the original neural fits and normalization. F5 also did not select
hyperparameters. Group membership, not a generic `evaluation_stage` field, establishes the role:
some archived calibration rows have `evaluation_stage=outer_test` while their explicit
`data_role=calibration`, `fold=F5` and `outer_fold=F3` identify the reserved population.
Require all these explicit role fields to agree with the declaration.

The original six-fold T13 final ensembles trained on every other development group. Relabeling
those fitted-on groups as independent calibration would invalidate this design. Their separate
inner calibration members also selected noise on the tuning validation population and then
transferred it to different final weights. They are not interchangeable with the clean ensemble.
No six-fold, zero-training calibration experiment is established by this F3 preparation.

Observed artifact inventory: the saved h5 references contain 2,817 F5 origins across eight events
and 2,202 F3 origins across five events. Source: the sealed `artifact_inventory.json`, `roles`.
F3 has eligible references for Barcelona, Silverstone and Spielberg; Montreal has none at h5.
Keep Montreal visible as unavailable rather than implying evaluation of every declared circuit.

## Fixed prediction and replay contract

Use h5 only, phi=0.06, five equal-weight M2 components and the original frozen development data.
Rebuild input histories using the parent's exact normalization and original eligibility rules.
Require the last three clean observations at original laps t-2, t-1, t in the same stint and a clean
target at original lap t+5 in that stint. Retain source flags and the strict gap-below-1.0-second
traffic exclusion. Do not add a slow-lap filter or reconstruct a new normalization.

For member e, calculate the median of its last three residuals `y_i - shape_e(i)` and add this
offset to its future shape. Preserve the parent's component scales, including the original
mean-all offset-variance contribution. This isolates the interval correction from a new noise
or offset-uncertainty estimator. Reuse `anchor_predictions` from `eval/quality_anchor.py`.

Before accepting anchored predictions, reproduce the parent's `mean_all` component means and
scales at every selected h5 origin in both roles within 1e-8 seconds. Check all five components
and their exact mixture moments. Replay failure blocks the experiment; it does not authorize
refitting or relaxing the tolerance. The bounded remote preflight uses eight deterministic
lexicographically ordered origin keys per role and estimates no scale or outer-test metrics.
Full execution verifies all origins, not just the preflight sample.

## One predetermined correction

Compute the raw anchored mixture mean m and exact central 90% bounds l,u on F5 only.
For each calibration endpoint define
`r = (m-y)/(m-l)` when y<m, otherwise `r = (y-m)/(u-m)`.
Use the same weighted empirical quantile convention as `eval/calibration.py`: sort r stably and
take the first value whose cumulative normalized weight reaches 0.90. Each event receives equal
total weight, divided equally among its eligible origins. Require at least two calibration events.
Set `a = max(weighted_quantile_0.90(r), 1e-6)`. Zero/nonfinite interval denominators, nonfinite
scores or insufficient events are errors. No circuit-specific factor or fallback is allowed.

Apply the full-mixture transform to every calibrated component:
`mu_e_new = m + a * (mu_e - m)` and `sigma_e_new = a * sigma_e`.
The mixture mean stays m and its variance becomes a-squared times the original mixture variance.
Both shrinkage and widening are allowed. Do not reuse the old mean-all calibrator for this anchor.
Hash and save the recipe, calibration endpoint keys, weights, model and normalization identities
before computing outer-comparison scores. Never select a or revise the recipe using F3 errors.
No exchangeability, finite-sample conformal or circuit-conditional coverage guarantee is claimed.

## Evaluation and interpretation

Compare `median_last3_raw` and `median_last3_scaled` on exactly the same F3 origin keys and targets.
Report RMSE, MAE, signed bias (prediction minus observation), exact mixture CRPS, central 50%/90%
coverage and interval widths.
Point metrics must agree within floating-point tolerance because the mean is unchanged.
Publish pooled-origin, equal-event, per-event, per-circuit and per-compound summaries with origin,
event and stint counts. Equal-event RMSE is the square root of the mean event MSE; equal-event
MAE, CRPS, coverage, width and bias are the means of their event-specific values.
Retain adverse outcomes and small strata. No bootstrap intervals or new quality pass thresholds
are introduced for this descriptive pilot. Missing calibration endpoints are not silently dropped.

The favorable case is inexpensive reuse of genuinely reserved calibration data, with a paired
comparison that isolates scaling. The realistic counterexample is that global shrinkage improves
pooled width or CRPS while worsening one circuit's coverage. Report that outcome without tuning
another factor. F3 does not contain Monaco, so this study cannot demonstrate repair of Monaco's
undercoverage. Different weights/training populations also prevent attributing a difference from
the original T13 predictions solely to calibration. This is not a physics-versus-B0 comparison.

## Execution and evidence handoff

Next implementation: a thin Colab notebook over a reusable saved-model runner. It must enforce
hosted L4, Python 3.12 and float64, verify the sealed artifact inventory and fail on any source,
split or replay mismatch. Do not invoke `run_clean`, which can start the original 25 fits.
Model loading needs a clean-pilot adapter; the existing T13 `job.json` loader is not compatible.
No optimizer or normalization fitting is constructed. Source inspection alone does not establish
that current JAX serialization and solver behavior reproduce the archived forecasts.

Persist hash-bound per-origin forecasts, process logs, elapsed times and the frozen scale recipe.
Resume compatible completed origins without recomputing them; preserve failed attempts. Use a
new run identity and output folder. Export an archive with its SHA-256 receipt and numerical report
before rendering optional figures. Verify source/model hashes before and after execution.
The sealed local inventory is under `data/method_declarations/anchor_calibration_f3_v1_20261115/`.

Runtime and compute-unit cost remain unknown until the user-run bounded preflight. Zero model
fits does not mean zero inference time or credit usage. No runtime allocation, fitting, inference,
upload or training was performed during this declaration. The remaining T13 evidence and G2/P2,
H2, predictor freeze, simulator and temporal-holdout work remain open.
