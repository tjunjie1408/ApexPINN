# Quality-anchor extension v1: declared comparison

Method ID: `apexpinn.quality_anchor_extension/v1`.
Declared on 2026-11-13, after review of the F2/F5 pilot and before producing any
extension anchor outcomes. Status: **DECLARED; EXECUTION NOT RUN**.

This declaration fixes the remaining-fold comparison the user requested. It
does not authorize inference, fitting, uploads, runtime allocation or publication.
The existing pilot and original scientific results remain unchanged. The
implementation and cloud handoff are separate pending work.

## Question and boundaries

Does the same past-only anchor change improve h5 predictions on F1/F3/F4/F6 with
the original trained M2 and B0 models?

The strongest case for the change is that a recent robust residual offset can
reduce the influence of old residual trends and extreme historical observations.
The counterexample is a stable stint where a short window discards useful history
and increases noise or bias. Similar gains in B0 would support a shared anchoring
effect without establishing a physics-specific advantage.

These development folds' original v1 results have already been inspected. This
is a prospectively fixed extension of a post-hoc study, not an untouched
confirmation set. Do not tune estimators, noise scales, filters, replay tolerance
or model parameters after reading extension outcomes. The original weights and
hyperparameters were selected under mean anchoring, so this tests changing
inference with those fixed weights, not an optimally retrained system.

## Fixed population and comparison

The machine-readable declaration is
[`configs/quality_anchor_extension_v1.yaml`](../configs/quality_anchor_extension_v1.yaml).
All numerical settings below are retained from the pilot unless the different
extension population is explicitly named.

| Fold | Expected original h5 origins |
| :--- | ---: |
| F1 | 2,292 |
| F3 | 2,202 |
| F4 | 2,768 |
| F6 | 1,891 |
| Total | 9,153 |

Counts are **Inferred** from the frozen original forecasts and verified six-fold
review: total = 2,292 + 2,202 + 2,768 + 1,891. Each of the same eight model/arm
combinations must score the identical 9,153 endpoints, giving 73,224 arm forecast
records. The audited extension contains 27 events, 993 stints and 15 circuits,
counted from those original records. The local declaration inventory binds exact keys, original target and
provenance fingerprints, source archives and deterministic preflight keys. These
counts are not independent sample sizes.

Use only phi = 0.06, h = 5, five existing members per model and the original
minimum of three consecutive clean historical laps. Preserve Gold, original
normalization, heat-proxy history/future scenario, target correction, traffic
filter and endpoint eligibility. Do not drop slow-but-originally-scored laps,
trim tails, clip predictions or repair pairing by intersection. No temporal
holdout is read. Zero new fits, optimizer updates, tuning trials or calibration
fits are included.

| Arm | History window | Residual location |
| :--- | :--- | :--- |
| `mean_all` | All originally scored laps at or before t0 | Arithmetic mean |
| `median_all` | Same history as the control | Median |
| `mean_last3` | Exact original laps t0-2, t0-1, t0 | Arithmetic mean |
| `median_last3` | Same three consecutive laps | Median |

For each member m, compute residuals `r_m(tau) = y(tau) - f_m(tau)` on that window.
Predict `f_m(t0+5) + location(r_m)`. Use the conventional average of the two middle
values for an even-sized median. Estimate the location from residuals, not raw
lap-time medians. Evaluate each member's shapes once per origin and reuse them
across all arms.

The unchanged **primary** is M2 `median_last3` versus M2 `mean_all`, pooled over
the four extension folds only:

```text
primary reduction = 1 - RMSE(M2 median_last3) / RMSE(M2 mean_all)
```

Positive favors the changed anchor. B0's same-arm contrasts and the remaining
factorial contrasts are secondary mechanism comparisons. Do not promote a better
secondary arm to primary after seeing results. Compare matching anchors when
discussing model differences; unchanged B1-B3 scores are historical context.

If a combined six-fold summary is later produced, mark it secondary and preserve
pilot versus extension labels. Do not mix the completed pilot into the extension
primary or call the combined sample an independent confirmation.

## Exact uncertainty and analysis

For control replay, reproduce the original component uncertainty, including the
original history-offset term. For all alternative arms, retain the original
saved predictive component scales exactly. No test-residual noise estimate or
new interval multiplier is allowed.

Use equal-weight mixture mean and variance:

```text
mean = mean(member_means)
variance = mean(original_component_scales**2) + var(member_means, ddof=0)
```

Compute CRPS and interval quantiles from the exact mixture, without a
maximum-member-noise floor or a Gaussian approximation to the mixture. Retaining
old scales is a controlled comparison, not an uncertainty-calibration guarantee.

Retain the paired race-then-stint percentile bootstrap: 2,000 draws, seed 0 and
95% intervals, with identical resampled keys across arms. These are conditional
on fixed models and do not capture training randomness or post-hoc method
selection. A nonpositive primary reduction does not improve pooled RMSE; an
interval spanning zero remains inconclusive. A positive interval does not by
itself establish a generally better predictor or close a project gate.

Report RMSE, MAE, signed bias, CRPS, 50%/90% coverage and width, event/stint/origin
counts, pooled and by fold/circuit/compound. Retain adverse results, original
eligibility rejections and paired worst-control cases. Do not infer conditional
calibration from pooled coverage or tune a circuit-specific correction on these
extension test outcomes.

## Provenance and preflight requirements

Before bulk inference, verify archives and every selected payload, the original
frozen decisions, numerical core source identities, exact trained member states,
original forecasts and reconstructed Gold/normalization identity. The original
runner used F1's parquet as its common input carrier; reproduce the archived
fold transform rather than assuming a standalone fold parquet has the original
evaluation-frame identity. Refit no normalization.

For each fold, preflight two deterministic eligible origins: minimum t0 and
maximum t0, breaking ties by canonical `(fold, event_id, stint_id, t0, horizon,
phi)` order. Their exact keys are frozen in the declaration inventory. Both M2
and B0 must replay. These origins belong to the full population and should be
cached for reuse. Preflight is a phase of the 9,153-origin study, not an
eight-origin substitute study, and produces no alternative scores.

All 9,153 original controls must then replay before any alternative-arm
evaluation. Require exact keys, targets and base provenance, and absolute
differences no greater than **1e-8 s**, relative tolerance zero, for member means,
member scales, ensemble means and ensemble sigma. A mismatch stops execution.
Do not relax the tolerance, exclude the case, refit or substitute a model.

Retain the pilot's B0 restoration approach: original coefficients if available,
otherwise deterministic algebraic inversion of the first canonical h1 record
per compound/member. For a frozen h1 member prediction:

```text
slope = (saved_member_mean - mean(y_history)) / (t0 + 1 - mean(tau_history))
```

Recover the original noise through the canonical component-scale equation and
verify at different origins with saved h3 and h10 controls, as in the pilot.
No future observed target enters this inversion and no regression is performed.
Missing restoration or validation evidence blocks execution; it does not permit
a fresh fit, a different scientific population or silent scale substitution.

### F1 recovered-source route

The original F1 archive has five finished final fits and both raw and calibrated
model files for every member. Its original process exited 1 and has no native
`job.json`; recovered evaluation status is `RECOVERED_EVALUATION_COMPLETE`.
These are **Observed** source facts, not a new execution claim.

Execution support must consume that recovery evidence explicitly. Verify its
archive/declaration/forecast/method/Gold links against the original archive,
plus each raw model's fit identity/state and the calibrated payload hash. Restore
the original calibrated noise from the saved model, verify that calibration
changed only the declared noise leaf, and require distinct original M2 members.
Check the recovered ensemble identity when provided by the recovery evidence.
Do not estimate missing scales from outer-test targets or replace calibrated
weights with raw models silently. If the required evidence is missing or cannot
be verified, block F1 execution without fitting anything.

Keep the original exit 1 and recovery status in the new provenance record.
An explicit recovered-member input descriptor is acceptable; fabricating a
native successful `job.json` or relabeling the old process as successful is not.
The new forward-inference run will have its own execution status.

### F6 cross-device route

The F6 source is the original Kaggle T4 result with a `run/` archive prefix.
F3/F4 use native original Colab jobs. Preserve these source method/device
identities. The extension execution environment is user-launched hosted Colab
L4, Python 3.12, float64, with the pilot's declared numerical package versions.
Check archived numerical compatibility and retain unknown provenance as unknown.

In particular, T4-to-L4 replay equivalence for F6 is **NOT RUN**. It must pass the
same tolerance, including the preselected long-history case. No bitwise
cross-device equivalence or successful restoration is inferred from file presence.
A failure requires a separate execution-equivalence investigation, not an
automatic tolerance change or CPU fallback.

## Execution and version boundaries

The current `run_quality_anchor.py` pipeline is deliberately fixed to the pilot
method and F2/F5. It does not yet accept this declaration. F1 recovery-aware
restoration, extension population support, preflight ordering and an extension
handoff/notebook are **NOT IMPLEMENTED**. Do not bypass the current validator or
edit the pilot YAML to run four more folds.

Use a new extension output root and input/source manifests. Per-origin checkpoints
must bind the complete extension key set and source/model/data/config identities;
resume only compatible committed cases. Keep timestamped logs, adapter wall
clocks and unknown uncommitted interruption overhead. Pause limits are execution
controls, not sample-selection rules. Runtime and compute-unit cost remain
**Unknown / NOT MEASURED** for this extension.

Save numerical evaluation before rendering, and retain report-only recovery
without inference. Partial runs remain partial. Preserve S1, all original v1
results and the completed pilot. This declaration snapshot gets its own receipt;
subsequent scientific changes require a new version and separate outputs.
No G2/P2 acceptance, predictor freeze, simulator completion or holdout/C6 decision
is made here.

## Declaration evidence

Source population: the original six-fold review and verified forecast archives,
referenced locally by `data/reviews/m2_mid_sixfold_20261112_final_v1/`.
Parent pilot evidence: the verified complete import under
`data/quality_anchor_imports/quality_anchor_v1_pilot_01_complete_20261113/`.
These are private local artifact references, not promised public downloads.

The hash-bound declaration inventory, document/config snapshots and receipt are
stored separately under
`data/method_declarations/quality_anchor_extension_v1_20261113/`.
Artifact inventory checks establish availability and fingerprints only; new
model deserialization, numerical replay, scoring and cloud execution are NOT RUN.

Next implementation is the explicit recovery-aware, inference-only extension
runner and thin notebook. It must pass no-fit fixture tests and artifact checks
before the user chooses whether to launch remote preflight.
