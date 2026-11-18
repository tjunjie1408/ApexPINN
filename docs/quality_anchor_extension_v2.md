# Quality-anchor extension v2: F4/C5 restoration exception

Declared on 2026-11-13 after explicit user approval, before any extension model restoration,
inference or alternative scoring. Status: **DECLARED, NOT RUN**. This revision inherits the
[sealed v1 protocol](quality_anchor_extension_v1.md) except for the single restoration check below.
The original v1 declaration and its blocked handoff remain unchanged and separately traceable.

## Reason and exact exception

Observed from the original frozen B0 export named by the six-fold sources manifest and
cross-checked with the archived Gold carrier: F4/C5 has 12 h1 records, 6 h3 records,
2 h5 records and zero h10 records. Saved final-fit records contain state hashes rather than
serialized coefficients. The user approved preparing an h3/h5 exception instead of refitting.

Only `F4/C5` changes its B0 restoration validation horizons from `(3, 10)` to `(3, 5)`.
All other extension fold/compound groups retain the original h3/h10 rule. No automatic fallback
is permitted for another missing horizon. The coefficient/noise inversion stays unchanged:
use the lexicographically first original h1 record and its past-only historical targets.
Do not use its future observed target to estimate coefficients or noise.

The fixed full key order is `(fold, event_id, stint_id, t0, horizon, phi)`:

| Role | Frozen key |
| :--- | :--- |
| Inversion source | `(F4, 2023_budapest, 2023_budapest:55:1, 8, 1, 0.06)` |
| h3 replay | `(F4, 2023_budapest, 2023_budapest:55:1, 9, 3, 0.06)` |
| h5 replay | `(F4, 2023_budapest, 2023_budapest:55:1, 9, 5, 0.06)` |

Both checks use an origin different from the inversion source. They share the same validation
history, so they are cross-horizon consistency checks, **not statistically independent samples**.
They use frozen predictive means and scales; future observed targets do not enter recovery.
Neither the two checks nor the h5 population is a new validation holdout. This is a narrower
restoration diagnostic than the unavailable h10 check. Any mismatch stops execution.

## Unchanged experiment

The four extension folds remain F1/F3/F4/F6 with every original h5 origin. The expected 9,153
paired origins and 73,224 arm forecasts are inherited from the sealed inventory, not new results.
The eight fixed preflight keys, primary M2 median_last3 versus mean_all comparison, B0 secondary
contrasts, four anchor arms, five members, phi 0.06, exact three-lap history requirement, data
filters, q scenarios, full predictive component scales, exact Gaussian mixtures, and paired
race-to-stint bootstrap (2,000 draws, seed 0, 95% interval) are unchanged.

Absolute control replay tolerance stays 1e-8 seconds with zero relative tolerance. All 9,153
original paired controls must pass before alternative scores are produced. Preflight is part of
the full denominator, not a replacement sample. There are zero new fits, optimizer updates,
hyperparameter searches or recalibration steps. F1 retains its recovered source with original
failed-execution provenance. F6 retains its original T4 source identity and requires the same
replay tolerance on hosted Colab L4, Python 3.12 and float64.

## Version and execution isolation

Use a new v2 input ZIP, declaration, output directory and RUN_ID. A v1 output cannot be resumed
as v2. The run binding records the actual v2 declaration digest and exception rule. The input
bundle includes both declarations and their hash-bound ancestry. Original models, forecasts,
frozen S1/G0/G1 evidence and completed F2/F5 pilot results stay unchanged.

Code preparation, successful input verification and source availability do not prove numerical
restoration or replay. Real model loading, preflight, full inference, empirical scores, runtime
and cost are **NOT RUN / Unknown** until user-launched execution. This revised development
comparison remains exploratory; it does not close G2/P2, validate a simulator or access the
unresolved temporal holdout/C6 population. Uploads and launches require separate user orders.

See the [v2 execution guide](quality_anchor_extension_v2_run.md) for the thin notebook and handoff.
