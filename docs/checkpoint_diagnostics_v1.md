# H2 M1 frozen-checkpoint diagnostic v1

Declared on 2026-11-17, after reviewing the F1 pilot results and before running this diagnostic.
Method: `apexpinn.h2_m1_frozen_diagnostic/v1` in
[`configs/h2_m1_diagnostic_v1.yaml`](../configs/h2_m1_diagnostic_v1.yaml).

This is a post-result diagnostic design. It is not a blinded confirmation of H1/H2, a new tuning
budget, or an approved training intervention. No runner, notebook, cloud handoff or execution seal
is implemented by this declaration. The user must launch any future remote model evaluation.

## Question and evidence boundary

Where does the saved M1 training error sit: in learned training offsets, within-stint curve shape,
or a mismatch between the diagnostic instrument and the frozen execution? How do the archived
initial loss scales affect interpretation of its reported objective?

Observed source: `data/reviews/h2_f1_pilot_20261117_v1/review.json` and
`saved_m1_diagnostic.json`. The five-lap M1 errors are large on both ID and OOD data. All reported
five-lap event blocks have positive mean error. Each final checkpoint committed 5,000 updates,
whereas its last logged pre-update raw losses are at step 4,999. These are different observations.

The earlier `data/colab_imports/m1_offsets_f1_mid_v1_recovered/diagnostic.json` found both offset
and residual shape contributions on the older T13 population. Its recovered computation and
original plotting failure remain recorded. It does not provide offset shares for the H2-reserved
population, and its values will not be pooled with this diagnostic.

Observed archived source: training offsets are optimized jointly with M1, not held fixed after
initialization. The fixed-offset-bug explanation is therefore contradicted by the code. The
preserved history anchor, loss normalizers and gradient clipping have not been shown to be causal.

## Competing explanations

| Candidate | Strongest case | Counterexample and discriminating observation |
| :--- | :--- | :--- |
| Training offset/shape compensation | Offsets and the nonlinear shape move together; joint Adam can leave compensation error. The older diagnostic observed this contribution. | Closed-form training-only offsets may still leave substantial shape error. Report both additive SSE components on the same frozen checkpoint. An offset-only explanation fails when nonzero shape SSE remains beyond numerical tolerance. |
| Within-stint shape misfit | Errors already occur on represented circuits and increase with forecast horizon. | Profiled shape error could be negligible at observed training laps. That weakens this explanation on that grid, but does not establish extrapolation accuracy. |
| Loss-scale or optimization effects | Initialization denominators differ between members, so similar normalized objectives need not mean similar errors in seconds. | Adam adaptation, clipping and gradient directions matter. Scalar loss/gradient norms cannot isolate a causal normalization effect. Audit the recorded scales; a causal test needs a later controlled training declaration. |
| Restore, batch or forecast-instrument mismatch | An incorrect offset order, normalization or noise assignment can invalidate diagnosis. | Exact identity checks and a small predetermined forecast replay can detect such mistakes. Replay agreement only validates those selected controls, not every origin. |

The read-only diagnostic measures contributions and checks the instrument. It cannot establish
that changing loss normalization, offsets, capacity or GPU hardware would improve held-out scores.

## Frozen inputs and population

- Parent execution: `apexpinn.h2_m1_f1_kaggle/v1`, M1/F1/mid, with the exact verified archive,
  job, declaration, Gold carrier, partition and source identities recorded in the YAML and local ledger.
- Inspect five `scale_fits` on their original `inner_fit` batches and five `final_fits` on their
  original `final_fit` batches. Member indices are 0 through 4, with saved seeds 1000100 through
  1000104. These are five seeds across two stages, not ten independent seeds.
- Reconstruct the H2 batches from their recorded fit-stint sets, row hashes and training-only
  normalization. Never substitute the older T13 batch construction or include reserved ID stints.
- Keep all members, including the poorly performing member. No selection by error, loss or noise.
- Preserve phi, Energy Index/heat proxy, traffic filtering, horizons, history rules, physical priors,
  architecture, parameters, noise calibration and exact mixture variance. Do not read the 2025 holdout.
- Original inputs, model files, checkpoints, forecasts and reports are read-only. New outputs have a
  separate method/output identity. Diagnostic code must not be inserted into the old sealed source tree.

The legacy offset helper has reusable decomposition arithmetic, but its run/job names, batch
construction and Colab-only guard do not support this H2/Kaggle execution unchanged. A dedicated
adapter is required. Invoking the old notebook is not an implementation of this design.

## Declared comparisons and quantities

For each training stint, use its original mask and frozen shape, with
`r_sk = y_sk - g_theta(tau_sk, ctx_s)` and `b_star_s = sum(mask_sk * r_sk) / n_s`.

The exact comparison is:

`MSE_trained = MSE_profiled_shape + sum(n_s * (b_trained_s - b_star_s)^2) / sum(n_s)`.

| Quantity | Units and denominator | Population and instrument |
| :--- | :--- | :--- |
| Saved-offset training RMSE | Seconds; square root of masked squared error over observed training laps | Each checkpoint's exact original training batch and committed offsets |
| Profiled-shape training RMSE | Seconds; same masked-lap denominator, with closed-form training offsets | Same frozen shape, batch and mask; no change to model or saved offset state |
| Offset contribution | Seconds squared and fraction of original training SSE | Same batch; decomposition identity checked before interpretation |
| Loss contributions | Original term units and dimensionless weighted objective | Archived pre-update trace rows and their original weights/normalizers/curriculum |
| Weighted component gradient norms | Saved parameter-space norm times its weight and curriculum | Archived trace only; not the norm of their sum or a reconstructed Adam update |
| Control replay error | Maximum absolute difference in seconds, separately for mean and sigma | Predetermined saved member/origin/horizon controls; not a new forecast-quality score |

Profiling offsets is a conditional least-squares calculation using training labels. It is a
counterfactual diagnostic, not a replacement predictor or a new neural fit. Full-stint labels may
not be used to create offsets for ID/OOD forecasting. A zero training-SSE denominator makes its
offset share undefined; report null rather than inventing a ratio. Report every member and stage
separately, with actual lap/stint counts. Do not pool overlapping stage populations.

For each archived trace row, reconstruct `sum_j lambda_j * c_j(t) * raw_j(t) / D_j`.
The curriculum applies to thermal, wear and monotonicity terms exactly as in the parent trainer.
Saved normalized gradient norms must still be multiplied by their weight/curriculum to describe
component magnitudes. Their vectors and cross-term cancellation are not recorded; do not infer
the total gradient, clipping activation or a causal optimization trajectory from those norms.

At the committed checkpoint, check training RMSE against the saved model's original training-noise
assignment, including the original floor. Do not compare it with `used_inner_noise_s`, which is
the separately calibrated noise used for forecasts. Do not require step-5000 values to equal the
step-4999 pre-update trace.

## Fixed selection and staged execution

The preselected metadata is in
`data/reviews/h2_m1_diagnostic_design_20261117_v1/selection.json`; the YAML pins its SHA-256.
Selection is performed now using only IDs, roles and horizons from frozen records, never error.
Within each of ID/OOD and each horizon, choose the smallest
`identity([method_id, "control", role, 0, *key])`, with the original key as tie-break.
There are eight origin/horizon controls in total. Preflight training stints are the three lowest
hash-ranked original final-fit stint IDs under the separately specified preflight rule.

| Phase | Work | Fixed budget | Output and stop rule |
| :--- | :--- | :--- | :--- |
| A: record audit | Check parent identities; reconstruct archived loss/gradient summaries | Saved JSON arithmetic only; no model loading | Stop if trace arithmetic or provenance does not reconcile. No inferred diagnostic result is filled in. |
| B: bounded preflight | Restore final member 0; diagnose the three fixed training stints and replay the eight controls | One distinct frozen checkpoint, eight member forecasts, zero optimizer updates | Check restore/batch/noise/decomposition/replay integrity, save outputs and measured time. Timeout after 600 process seconds requests termination. |
| C: full frozen diagnosis | Diagnose every original scale/final training batch; replay the final ensemble controls | Ten distinct saved checkpoints; 40 distinct final-member/control forecasts including verified preflight work | Reuse only hash-compatible completed units. Timeout after 1,800 process seconds preserves completed units. No automatic extension. |

Phases B/C run only on a user-launched hosted Kaggle T4 with one visible GPU, Python 3.12,
float64 and the original dependency versions. They run one model at a time. Shape-forward batches
have at most 32 original stints, preserving keys and masks. There are no new parameter gradients,
optimizer updates, neural fits, HPO trials, scale-calibration fits or bootstrap resamples.
Optimizer initialization may construct a deserialization template only; saved state is never advanced.
Loading a frozen checkpoint again after a process restart is not a new fit; record its overhead.

Controls on ID/OOD are replay/integrity checks only. They do not select variants, members or a new
configuration. Reproduce the archived per-member inner-noise assignment on a temporary forecast
view, without writing the original model. Compare saved endpoint component means/sigmas and the
exact equal-weight ensemble mean/variance. History uses only laps at or before each origin and
future features remain those of the original protocol.

Full execution waits for the user's review/order after preflight. The timeouts include loading,
compilation and computation after environment setup. They are operational caps, not measured
duration estimates or cloud-session guarantees. Runtime hours and GPU-memory sufficiency are Unknown
until measured. An out-of-memory failure stops this version; it does not reduce data, precision,
ensemble membership or tolerances silently.

The preflight checks saved noise-assignment metadata and the decomposition on its selected stints.
It cannot check full-batch training RMSE from a three-stint subset. That check waits for phase C's
complete original training batch. All workload caps and numerical tolerances above are declared
choices (`Assumed`), not observed runtime or model-quality results.

## Integrity and failure protocol

Exact hashes bind parent models, continuation state, optimizer/RNG state, offsets, normalization,
batch identity and source/dependency versions. Check input hashes before and after diagnosis.
Validate the checkpoint step, offsets and model equality using the parent noise-assignment rules.
Never initialize missing state, silently use a CPU backend or refit a missing checkpoint.

Declared numerical checks, not model-quality acceptance thresholds:

- Forecast endpoint means/sigmas and training-noise RMSE: absolute tolerance `1e-8 s`, relative `1e-8`.
- The additive MSE identity: absolute tolerance `1e-10 s^2`, relative `1e-10`.
- Reconstructed archived scalar objective: absolute tolerance `1e-10`, relative `1e-8`.

An identity or numerical check failure stops downstream computation. Keep the failed attempt and
partial units, investigate the mismatch, and use a new method version if the protocol must change.
Do not widen tolerances, redraw controls, filter adverse stints or retry a changed configuration
under the same cache identity. No threshold for "M1 fixed" is declared by this diagnostic.

## Monitoring, outputs and completion

Emit timestamped start/end events for loading, shape batches, replay and report/export. Persist
the last completed unit and counts. A 30-second heartbeat reports controller liveness only, not
proof of useful GPU progress. An unchanged stdout timer alone cannot establish a stall or success.

Store numeric arrays and metadata per stint batch, not one file per origin. Key each atomic unit by
method, source checkpoint, batch/mask, selection and numerical settings. Resume compatible completed
units only. Store declarations, trace summaries, per-member decomposition records, control replay,
process logs, status and a final numerical receipt before plotting or rendering a report.

Declare COMPLETE only after all ten unique checkpoint diagnostics, all original training rows and
all 40 unique final-member controls are accounted for with successful integrity checks. A partial
preflight or timeout is not a completed diagnostic. Package results separately with ZIP/receipt/SHA;
retain a report-only path so a renderer failure does not require model evaluation again.

No figures are drawn in this design. Future plots must follow the required figures4papers reference,
use saved numerical outputs, and export matching PNG at 300 dpi and SVG without PDF.

Any subsequent causal training experiment needs a new declaration, independently specified controls,
budget and user launch order. This design does not resolve G2, decide P2, freeze a predictor or start
the simulator. The completed negative pilot and the previous diagnostic remain unchanged.
