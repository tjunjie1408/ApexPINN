# Decision review after the frozen M1 diagnostic

Review date: 2026-11-18. Status: **LOCAL_DECISION_REVIEW_COMPLETE_NO_NEW_EXECUTION_ORDER**.
This is a decision framework, not a new method declaration, training budget or P2 decision.
P1's M2 engine and M1 comparator remain unchanged. No model or bootstrap was run in this review.

Preparation follow-up, 2026-11-18: the [separate uncertainty declaration](forecast_uncertainty_v1.md)
and [CPU notebook/guide](forecast_uncertainty_run.md) are now prepared. Production resampling is still
NOT RUN. The framework below remains the earlier decision review, not an execution result.

Execution follow-up, 2026-11-18: the [verified F1 results](forecast_uncertainty_review.md) complete
branch A. All eight intervals include zero. See that review for the remaining T13 choice.

## What the diagnostic changes

The [completed frozen diagnostic](checkpoint_diagnostics_review.md) establishes both offset and residual
shape contributions in the saved M1 checkpoints. Profiling training offsets does not remove the
remaining shape error, and neither loss normalization nor another training mechanism is established
as its cause. A successful restore/replay check does not establish useful forecasting accuracy.

The decision premise is therefore not that M1 must be repaired next. The shared evidence gap is
an incomplete comparison and scope decision, which additional models alone would not resolve.

Observed sources are pinned in local
`data/reviews/post_m1_diagnostic_decision_20261118_v1/{review.json,source_ledger.json}`:

- The full frozen diagnostic's import verification and original evaluation.
- The matched F1 pilot review and subsequent baseline checkpoint addendum.
- The historical original-T13 inventory dated 2026-11-15.
- The approved F1 pilot configuration and existing collector/resampling source.

The current check reread all six saved forecast files, verified their job hashes and reproduced the
prior point metrics exactly. It covers 55,419 saved records, or 18,473 per model: 8,670 ID and 9,803
OOD forecasts across all four horizons for each of M1/B1/B3. No new forecasts were generated.

## The comparison that still needs uncertainty

Observed primary-horizon results below use F1, phi 0.06, horizon five laps, identical matched
targets and origin eligibility, and the preserved Kaggle M1 versus Colab baseline identities.
Each model has 2,097 ID and 2,292 OOD forecasts at this horizon. Source: the verified pilot
`review.json` metrics, reproduced from its original saved forecast files in this review.

| Model | ID RMSE (s) | OOD RMSE (s) | OOD / ID RMSE |
| :--- | ---: | ---: | ---: |
| M1 | 12.459870 | 11.087629 | 0.889867 |
| B1 | 0.988147 | 0.921450 | 0.932503 |
| B3 | 0.967217 | 0.926836 | 0.958250 |

The favorable M1 ratio coexists with much worse absolute errors. Uncertainty for that relative
statistic must retain the absolute errors beside it. A ratio interval would not establish good
accuracy, predictive-interval calibration or the full cross-fold H2 hypothesis.

Production paired bootstrap remains **NOT RUN** in the pilot review and checkpoint addendum.
This is a cheaper unresolved question than another neural fitting experiment.

## Branches and shared prerequisites

The costs below count new neural fits, not GPU hours, money or equal amounts of work. M1 and M2
fits have different training programs. Runtime, current credits and unreviewed cloud attempts are
Unknown. The historical count assumes missing cells have consumed no compatible budget elsewhere.
The M2 subset is contained in the full-matrix branch; these counts must not be added together.

| Branch | Strongest case | Counterexample or limit | New fitting scope and stopping point |
| :--- | :--- | :--- | :--- |
| A. Finish uncertainty on the saved F1 pilot | Verified predictions already exist; improves interpretation without changing a predictor | One fold and a potentially misleading ratio cannot establish broad model quality | 0 new fits/predictions. Stops at a scoped F1 uncertainty report; recommended first |
| B. New paired M1 causal control | A controlled intervention could distinguish offset optimization from other mechanisms | Analytic offset improvement is guaranteed on training labels and may not improve prospective shape forecasts | Budget Unknown until separately declared. Stops at a post-result mechanism experiment, not replacement of old evidence |
| C. Original M2 low/high-phi main jobs | Advances sensitivity evidence for the already chosen engine | Does not fill M1 comparisons, ablations or H2 reservations; it does not establish superiority | Conditional 360 fits: 12 cells times 30, from the historical inventory. Stops at partial original T13 evidence |
| D. Complete the original comparative grid | Most faithful to the original declared comparison | Large conditional budget; some partial work may already exist, and completion can still produce adverse outcomes | Conditional 1,590 fits: 17 M1 main times 30 + 12 M2 main times 30 + 72 M1 ablations times 10. Grid coverage is not G2/P2 acceptance |

The conditional counts are inferred from the 2026-11-15 inventory and original main/ablation
accounting, not a refreshed cloud execution census or a purchase recommendation. The newer H2
M1 job explicitly records `original_T13_cell: false`; its different reserved training population
and this diagnostic do not fill original T13 cells. No existing trial or partial checkpoint may
be discarded to satisfy a count.

```text
Observed S0: frozen sources and matched F1 records verified; cost 0 new fits
  |
  +--> Inferred A: saved F1 uncertainty; 0 new fits
  |      --> TERMINAL: scoped pilot report, not full H2/G2
  |
  +--> Unknown S1: explicit scope, existing attempts and available budget
         shared prerequisites for every new-fit branch
         |
         +--> Assumed B: new M1 intervention; fit budget undeclared
         |      --> TERMINAL: mechanism evidence only
         +--> Inferred C: original M2 sensitivity; conditional 360 fits
         |      --> TERMINAL: partial T13 evidence
         +--> Inferred D: original grid; conditional 1,590 fits
                --> TERMINAL: coverage, then scientific/P2 review
```

The shared prerequisites are source/data isolation and a reviewed execution scope, not a demand
to reopen the existing P1 choice. Every new-fit branch also needs a current checkpoint/budget
reconciliation and a user launch order. Branch A needs a separate analysis adapter/declaration,
but no model fitting or model inference.

## Recommended next task

Prepare a separately versioned, saved-forecast-only uncertainty declaration and thin remote
notebook for the mixed-platform F1 pilot. Keep the existing pilot's 2,000 replicates and seed 0,
original event-then-stint resampling, shared weights across models/roles/fold copies, and the
log-ratio contrast `log(OOD/ID)_M1 - log(OOD/ID)_baseline`. These settings already exist in the
approved pilot configuration and `h2_report.bootstrap_contrasts`; this review does not execute them.

Keep horizon five primary and report horizons 1/3/5/10 without selecting results by significance.
Intervals are 95% per comparison, not simultaneous coverage across baselines/horizons. Undefined
replicates must remain visible: the existing rule marks a comparison INCOMPLETE if any replicate
is undefined, rather than silently dropping, redrawing or changing the resampling scheme.
This concerns uncertainty of a comparison statistic, not recalibration of model prediction bands.
It is conditional on the frozen ensembles and the selected F1 split; it does not capture uncertainty
from retraining or establish generalization across the remaining held-out circuit groups.

The existing `h2_report.collect` requires a consistent declared execution identity and complete
declared job set. M1 and B1/B3 have different preserved platform identities. Do not fabricate a
common declaration, relabel jobs or weaken that collector's guards. A separate saved-only adapter
must consume the independently verified mixed-platform evidence while preserving all identities.

NumPy resampling can use remote CPU execution, with no GPU model work. The user still launches it;
local production resampling is not authorized. Runtime and platform availability remain unmeasured.
First prepare and validate the declaration/adapter, then use a bounded remote timing preflight.
Save numerical results before rendering/export and retain the original negative forecasts.

This review creates no new uncertainty declaration, runner, notebook or intervals. Those are the
next preparation task. The strongest alternative is to leave this narrow uncertainty question open
and explicitly review a reduced engine-focused study with the user; that would be a separate scope,
not equivalence to the original study or automatic G2 closure.

M1 retraining can be reconsidered if the research question specifically needs a mechanism test.
Additional M2 work can be selected after the uncertainty/scope review and checkpoint reconciliation.
No rung is selected for P2: the diagnostic supplies neither real-data likelihood profiles for R1,
the complete stall/remedy evidence for R2, a decisive physics-versus-baseline interval for R3, nor
closure evidence for R4. P2 remains user-owned.
