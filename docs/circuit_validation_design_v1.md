# H2 known-circuit validation design, proposal v1

Status: **PROPOSAL_NOT_SEALED_NOT_RUN**, prepared 2026-11-15. This document proposes a separate
experiment. It does not amend the frozen T13 declaration, select P2 or authorize remote execution.
Original development results have already been reviewed, so any eventual experiment must be
described as a follow-up, not a newly blinded confirmation of the original preregistered hypothesis.

## Question and comparison

Observed requirement: local PRD section 4 defines H2 as M1 having a smaller performance drop from
known-circuit validation stints to unseen circuits than B1 and B3. The metric is the ratio of
unseen-circuit RMSE to known-circuit RMSE. P1 already selected M2 as engine and M1 as comparator.

Proposed primary comparisons remain M1 versus B1 and M1 versus B3. Include M2 as an explicitly
secondary engine comparison, without renaming it as the original H2. Use all six configured outer
folds for the eventual comparison. Begin with F1, the first configured fold, as an engineering pilot,
not a favorable-fold selection or a hypothesis decision. Proposed initial phi is mid, 0.06 s/lap.
Retain horizons 1, 3, 5 and 10, with h5 primary. A mid-only study cannot establish phi robustness.

For model m, define R_m = RMSE_OOD,m / RMSE_ID,m. OOD means unseen circuits; ID means reserved
stints from circuits represented in that model's training data. Report RMSE and MAE for both roles,
their sample counts and R_m. Compare log(R_M1) - log(R_B1) and log(R_M1) - log(R_B3); negative
values favor H2's direction. M2 contrasts carry separate secondary labels. Zero/nonfinite RMSE or
empty roles make a ratio undefined; do not insert an arbitrary denominator floor.

A small ratio can accompany poor absolute accuracy. Retain both absolute errors and the ratio;
do not interpret ratio improvement alone as a better forecasting engine.

## Proposed reservation of whole stints

The numerical choices below are proposed settings, not empirically optimized values.

1. Preserve the original development-only event eligibility, scoring flags and stint identities.
   Exclude ineligible events using the already established original-lap event gate. Do not read 2025.
2. Within each eligible event and supported physical compound, rank all original whole-stint IDs
   by SHA-256 of compact ASCII JSON
   `["apexpinn.h2_stint_split_proposal/v1", 0, event_id, compound, stint_id]`, breaking hash ties by
   stint ID. The seed is fixed at 0. Do not rank by lap time, model error or number of forecast origins.
3. Reserve the first floor(n/5) stints in each block for ID validation. Keep every lap of a reserved
   stint out of fitting, tuning, normalization, noise estimation and training loss normalizers.
   Blocks with fewer than five stints reserve none and remain visible in the population report.
4. Share the partition across models, phi settings and outer folds. For a given outer fold, all
   stints on its circuits are OOD regardless of their global reservation label. All seasons of an
   outer circuit stay outside that model's training and tuning. Never split laps of one stint.
5. Other circuits' reserved stints form ID; their remainder forms the final-fit pool. Fail if a
   proposed ID circuit has no usable final-fit stint. Do not reassign a difficult or short validation
   stint after seeing forecasts. Eligibility may leave reserved stints without valid origins.

Whole-stint reservation matches the stated known-circuit question and permits within-event
conditions to be shared. It does not establish generalization to unseen events, drivers or seasons.
The same driver's other stints may be in training. Whole-event reservation would reduce shared-event
dependence, but test a different, narrower event-transfer question and exclude circuits without
multiple eligible races. Keep that as an alternative requiring its own declaration, not a hidden
replacement for this split. Event-level uncertainty must retain the within-event dependence here.

## Data-only feasibility preview

Observed source: `data/reviews/h2_validation_design_v1_20261115/split_preview.json`, its SHA-256
receipt and source ledger. Only metadata/quality columns in the explicit frozen development Gold
carrier were inspected. No target values, model predictions or residuals were inspected or scored.
The preview applies the proposed partition; it does not fit a new normalization or run the guards.

| Population | Observed count | Meaning |
| :--- | ---: | :--- |
| Original carrier | 51,024 rows, 46 events, 2,648 stints | Includes events excluded by the frozen gate |
| Eligible event population | 40 events, 2,239 supported stints | 409 stints belong to excluded events |
| Proposed global reservation | 402 stints | Not a count of valid forecast origins |
| Proposed global fit remainder | 1,837 stints | Outer circuits are still removed separately |
| Small event/compound blocks | 23 blocks | Reserve zero stints; retain this limitation |

For proposed F1/F2 outer/inner roles, the same source gives:

| Role | Original stints | With at least three frozen usable laps |
| :--- | ---: | ---: |
| F1 unseen-circuit evaluation | 493 | 342 |
| Known-circuit ID reservation outside F1 | 312 | 246 |
| Final-fit remainder outside F1 | 1,434 | 1,158 |
| Inner-fit remainder outside F1/F2 | 1,237 | 1,002 |
| Inner-validation remainder on F2 | 197 | 156 |

These counts are metadata feasibility checks, not executed training-batch or scoring counts.
The final guards must also check context, original lap continuity, target cleanliness and horizon.
The preview verifies disjoint role keys and surviving training support for ID circuits in every fold.
The partition must be sealed with exact role lists and input hashes before future numerical results.

## Training, tuning and evaluation roles

Use the existing cyclic next circuit group as the inner holdout, after removing all ID-reserved
stints outside the outer fold. For F1 this is F2. Tuning fits use the remaining inner-training circuits;
tuning scores use only nonreserved stints on the inner circuits. Every candidate sees the same
precomputed eligible inner origins. Select by inner h5 RMSE only, with the existing deterministic
tie-break. ID and OOD errors never select a candidate, seed, epoch, anchor or stopping rule.

Preserve five members and twenty trials for M1, M2, B1 and B3. Preserve the existing candidate grids,
seeds, model equations, step budgets, optimizer/checkpoint rules, O3 target and traffic filter.
M1/M2 each retain five separate fixed-configuration inner scale fits and five final fits. B1/B3 retain
their twenty-trial and five-final-fit baseline accounting. This proposal introduces no new posthoc
calibrator or anchoring rule: use the original all-visible-history mean-offset forecast contract.

Fit final members on the nonreserved remainder of all outer-training circuits. The exact same final
ensemble and role-specific training normalization must score both ID and OOD. Evaluate past-only
histories through the existing origin guard, including the three consecutive clean historical laps,
unchanged traffic gate, clean target and future-q scenario. A validation stint may supply its past
history for its forecast offset; it may not supply future labels to training or anchoring.

Previously saved models cannot supply this independently reserved ID test: their training included
these stints. Their selected hyperparameters, fitted q statistics, offsets, scales and optimizer states
may also encode validation data. Reuse source code and fixed candidate grids, not those fitted
artifacts. Old OOD forecasts remain historical context; they cannot be the new ratio numerator.

## Implementation boundaries that must be addressed

Observed from `data/gold.py`, `data/guards.py`, `eval/protocol.py`, `train/physics_study.py` and
`train/baseline_study.py`:

- Current normalization and training selection are circuit/event based. Add explicit whole-stint
  inclusion provenance for H2. Filtering only the training batch leaves ID leakage through fitted
  q bounds, circuit q means and inner noise scales. Rebuild these from authorized fit rows only.
- Preserve the event gate computed from all original laps before applying role masks. Removing
  reserved stints must not change the denominator of the telemetry-missing event gate or turn a
  wet/ineligible event into an eligible one. Keep complete original stint rows for context/continuity.
- Current `_validate_fold` selects unseen circuit folds and requires global-training q context.
  It cannot simply receive the ID population. Add an explicitly identified H2 ID evaluation path
  that keeps the recorded outer fold, validates reserved stint membership and uses training-circuit
  context means from fit rows. OOD retains the global-training fallback. Do not relabel ID circuits
  as outer circuits, mutate `split_fold` or weaken existing LOCO guards.
- Bind prepared inputs, optimizer checkpoints, forecasts and reports to method, role manifest,
  outer/inner fold, phi, source/data/config hashes and exact normalization fit-row keys. Reject
  legacy checkpoint reuse. Include explicit ID/OOD roles in record/cache identities.
- Keep this under a new method/output identity. H2 fits must not be counted as original T13 cells
  merely because model/fold/phi names match. Failed and partial trials still consume their slots.

## Metrics and uncertainty proposal

Use exactly matched forecast keys across models within each role; publish every unavailable or
failed key and raw count. Do not silently let one model's failures improve its comparison population.
ID and OOD keys are different populations and are not paired origin by origin. For pooled R_m,
pool squared errors within each role before taking square roots; also report per-fold ratios and
an explicitly separate equal-fold summary. Repeated ID appearances across outer folds are not
independent observations and must be identified by original event/stint keys.

Proposed uncertainty uses the existing 2,000-resample event-then-stint hierarchy with seed 0,
extended to share the same original event/stint multiplicities across models, roles and outer folds.
Resample original event clusters globally, then original stints within each sampled event; preserve
all linked fold/role records rather than independently resampling copies. Use shared resamples to
calculate each ratio and log-ratio contrast. Do not pair unrelated ID/OOD origins or bootstrap laps
independently. Report per-comparison 95% intervals, not a familywise 95% claim. Preserve undefined
replicates and their counts; do not redraw until a favorable or finite interval appears. Report a
complete interval only if all declared replicates yield its statistic, otherwise mark it incomplete.

The pilot establishes execution and integrity only. Report the eventual full comparison in either
direction; no post-result acceptance threshold, favorable seed selection or hidden phi sweep.
Ratio uncertainty and future runtime remain Unknown until authorized remote execution.

## Cost, sequencing and completion boundaries

Inferred from existing execution accounting, assuming every proposed cell is fresh:

| Proposed scope | Conditional fit slots | Formula |
| :--- | ---: | :--- |
| One-fold M1/B1/B3 primary comparison | 80 | 30 + 25 + 25 |
| One-fold primary plus M2 engine arm | 110 | 80 + 30 |
| Six-fold primary at mid phi | 480 | 6 * 80 |
| Six-fold primary plus M2 at mid phi | 660 | 6 * 110 |

These are fit counts, not GPU hours, credit quotes or authorization. Evaluation, diagnostics,
resampling and any interrupted overhead are additional. H2 is not another inference-only reuse
of the completed F1-F6 models. Do not use calibration replay timings to estimate this training cost.

Next preparation is a reusable role-aware runner with no-fit leakage/identity tests, followed by
a thin notebook and sealed handoff after scope review. Required checks include whole-stint
disjointness, no ID statistics in normalization/tuning/scales, future-label perturbation invariance,
no event-gate changes, correct known/unseen q context, exact ID/OOD ensemble identity, legacy
checkpoint rejection and synchronized cluster resampling. A mocked local test is not a completed
H2 experiment. Real fits, inference and bootstrap belong to user-launched remote execution.

Implementation follow-up: the [role-aware runner and no-fit checks](circuit_validation_run.md) are authored.
The B1 mid-fit continuation limitation is explicit and needs a recovery-policy declaration before
sealing. Local mocked checks do not establish real-model parity or an H2 result. Declaration sealing,
notebook/cloud handoff, runtime allocation, real model execution/inference/resampling and G2/P2
acceptance remain NOT RUN. The original metadata feasibility preview is unchanged.
